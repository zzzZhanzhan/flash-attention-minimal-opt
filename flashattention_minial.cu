
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <random>
#include <chrono>
#include <iostream>



#define CHECK_CUDA_ERROR(err) \
    if (err != cudaSuccess) { \
        printf("CUDA Error: %s\n", cudaGetErrorString(err)); \
        exit(1); \
    }

const float INF = 1e9;


/**
* grid(batch_size, num_head)
* block(Bc)
* Q\K\V\O: [batch_size, num_head, N, d]
* l\m: [batch_size, num_head, N, 1]
*/
__global__ void flashAttentionMinimal(const float *Q, const float *K, const float *V, const int batch_size, const int num_head,
                                    const int N, const int d,
                                    const int Tc, const int Tr, const int Bc, const int Br, const float softmax_scale,
                                    float *l, float *m, float *O)
{
    int tx = threadIdx.x;  // 一个线程负责一行
    int bx = blockIdx.x; // batch_id
    int by = blockIdx.y; // head_id

    // Offset into Q,K,V,O,l,m - different for each batch and head
    // a [N, d] mat processed by each block
    int qkv_offset = (bx * gridDim.y * N * d) + (by * N * d); // gridDim.y = nh
    int lm_offset = (bx * gridDim.y * N) + (by * N);          // offset for l and m

    // Define SRAM for Q,K,V,S
    extern __shared__ float sram[];
    int tile_size = Bc * d; // size of Qi, Kj, Vj
    float *Qi = sram;
    float *Kj = &sram[tile_size];
    float *Vj = &sram[tile_size * 2];
    float *S = &sram[tile_size * 3]; // Bc * Br

    for (int j = 0; j < Tc; j++)
    {
        // Load Kj, Vj to SRAM
        for (int x = 0; x < d; x++)
        {
            Kj[(tx * d) + x] = K[qkv_offset + (tile_size * j) + (tx * d) + x];
            Vj[(tx * d) + x] = V[qkv_offset + (tile_size * j) + (tx * d) + x];
        }
        __syncthreads(); // such that the inner loop can use the correct Kj, Vj

        for (int i = 0; i < Tr; i++)
        {

            // Load Qi to SRAM, l and m to registers
            for (int x = 0; x < d; x++)
            {
                Qi[(tx * d) + x] = Q[qkv_offset + (tile_size * i) + (tx * d) + x];
            }
            float row_m_prev = m[lm_offset + (Br * i) + tx];
            float row_l_prev = l[lm_offset + (Br * i) + tx];

            // S = QK^T, row_m = rowmax(S)
            float row_m = -INFINITY;
            for (int y = 0; y < Bc; y++)
            {
                float sum = 0;
                for (int x = 0; x < d; x++)
                {
                    sum += Qi[(tx * d) + x] * Kj[(y * d) + x];
                }
                sum *= softmax_scale;
                S[(Bc * tx) + y] = sum;

                if (sum > row_m)
                    row_m = sum;
            }

            // P = exp(S - row_m), row_l = rowsum(P)
            float row_l = 0;
            for (int y = 0; y < Bc; y++)
            {
                S[(Bc * tx) + y] = __expf(S[(Bc * tx) + y] - row_m);
                row_l += S[(Bc * tx) + y];
            }

            // Compute new m and l
            float row_m_new = max(row_m_prev, row_m);
            float row_l_new = (__expf(row_m_prev - row_m_new) * row_l_prev) + (__expf(row_m - row_m_new) * row_l);

            // Write O, l, m to HBM
            for (int x = 0; x < d; x++)
            {
                float pv = 0; // Pij * Vj
                for (int y = 0; y < Bc; y++)
                {
                    pv += S[(Bc * tx) + y] * Vj[(y * d) + x];
                }
                O[qkv_offset + (tile_size * i) + (tx * d) + x] = (1 / row_l_new) * ((row_l_prev * __expf(row_m_prev - row_m_new) * O[qkv_offset + (tile_size * i) + (tx * d) + x]) + (__expf(row_m - row_m_new) * pv));
            }
            m[lm_offset + (Br * i) + tx] = row_m_new;
            l[lm_offset + (Br * i) + tx] = row_l_new;
        }
        __syncthreads(); // otherwise, thread can use the wrong Kj, Vj in inner loop
    }

}


void initial(float *data, int total_elements)
{
    unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
    std::default_random_engine generator(seed);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

    for (int i = 0; i < total_elements; i++)
    {
        data[i] = distribution(generator);
    }
}


void lanunchFlashAttention(
    float *d_Q, float *d_K, float *d_V,
    int batch_size, int num_head, int N, int d,
    int Bc, int Br, float scale,
    float *d_l, float *d_m,  float *d_O,
    float &kernel_time_ms
)
{
    int Tc = (N + Br - 1) / Bc;    // KV 的块数
    int Tr = (N + Br - 1) / Br;    // Q 的块数

    // 线程块大小
    dim3 blockDim(Bc);                   // KV 块大小
    dim3 grid(batch_size, num_head);     // batch_size (x) , num_head (y)

    size_t shmem = sizeof(float) * (Bc*d + Bc*d + Bc*d + Br*Bc);  // 共享内存

    // ================ CUDA EvENT 计时 ==================== //
    cudaEvent_t start, stop;
    CHECK_CUDA_ERROR(cudaEventCreate(&start));
    CHECK_CUDA_ERROR(cudaEventCreate(&stop));
    

    CHECK_CUDA_ERROR(cudaEventRecord(start));
    // 调用 kernel
    flashAttentionMinimal<<<grid, blockDim, shmem>>>(
        d_Q, d_K, d_V, batch_size, num_head, N, d,
        Tc, Tr, Bc, Br, scale, 
        d_l, d_m, d_O
    );

    CHECK_CUDA_ERROR(cudaEventRecord(stop));
    CHECK_CUDA_ERROR(cudaEventSynchronize(stop));
    CHECK_CUDA_ERROR(cudaEventElapsedTime(&kernel_time_ms, start, stop));

    CHECK_CUDA_ERROR(cudaEventDestroy(start));
    CHECK_CUDA_ERROR(cudaEventDestroy(stop));


    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaGetLastError());


}

int main()
{
    int batch_size = 32;
    int num_head = 12;
    int N = 1024;
    int d = 128;
    int Bc = 4;
    int Br = 4;
    float scale = 1.0f / sqrtf(d);

    // 计算总元素
    int total_elements = batch_size * num_head * N * d;

    int lm_size = batch_size * num_head * N;

    // 分配主机内存
    float *h_Q = new float[total_elements];
    float *h_K = new float[total_elements];
    float *h_V = new float[total_elements];
    float *h_O = new float[total_elements];

    // 分配 l 和 m 地址
    float *h_l = new float[lm_size];
    float *h_m = new float[lm_size];


    // 初始化数据
    initial(h_Q, total_elements);      // 初始化 h_Q
    initial(h_K, total_elements);      // 初始化 h_K
    initial(h_V, total_elements);      // 初始化 h_V

    // for (int i = 0; i < total_elements; i++)
    // {
    //     std::cout << h_O[i] << " " << std::endl;
    // }
    // std::cout << std::endl;

    for (int i = 0; i < lm_size; i++)
    {
        h_m[i] = -INF;
        h_l[i] = 0.0f;
    }

    // for (int i = 0; i < total_elements; i++)
    // {
    //     std::cout << h_Q[i] << " " << std::endl;
    // }
    // std::cout << std::endl;

    // 分配设备内存
    float *d_Q, *d_K, *d_V, *d_O, *d_l, *d_m;
    CHECK_CUDA_ERROR(cudaMalloc(&d_Q, total_elements * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_K, total_elements * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_V, total_elements * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_O, total_elements * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_l, lm_size * sizeof(float)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_m, lm_size * sizeof(float)));


    // 数据拷贝到设备
    CHECK_CUDA_ERROR(cudaMemcpy(d_Q, h_Q, total_elements * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_K, h_K, total_elements * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_V, h_V, total_elements * sizeof(float), cudaMemcpyHostToDevice));

    CHECK_CUDA_ERROR(cudaMemcpy(d_l, h_l, lm_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_m, h_m, lm_size * sizeof(float), cudaMemcpyHostToDevice));


    // 预热
    float kerneltime = 0.0f;
    for (int i = 0; i < 10; i++) {
        lanunchFlashAttention(d_Q, d_K, d_V, 
                        batch_size, num_head, N, d, 
                        Bc, Br, scale,
                        d_l, d_m, d_O, kerneltime);
    }


    // 调用 flashattention + 计时
    float kernel_time = 0.0f;
    lanunchFlashAttention(d_Q, d_K, d_V, 
                        batch_size, num_head, N, d, 
                        Bc, Br, scale,
                        d_l, d_m, d_O, kernel_time);

    printf("Kernel Time: %.4f ms\n", kernel_time);

    // 拷贝到主机端
    CHECK_CUDA_ERROR(cudaMemcpy(h_O, d_O, total_elements * sizeof(float), cudaMemcpyDeviceToHost));

    // for (int i = 0; i < total_elements; i++)
    // {
    //     std::cout << h_O[i] << " " << std::endl;
    // }
    // std::cout << std::endl;

    // 清理变量
    free(h_Q); free(h_K); free(h_V); free(h_O); free(h_l); free(h_m);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O); cudaFree(d_l); cudaFree(d_m);

}