#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <math.h>


#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <random>
#include <chrono>
#include <iostream>



#define CHECK_CUDA(err) \
    if (err != cudaSuccess) { \
        printf("CUDA Error: %s\n", cudaGetErrorString(err)); exit(1); \
    }

// ---------------------------------------------------
// 辅助结构
// ---------------------------------------------------
struct MD_F {
    float m;  // max
    float d;  // sum(exp)
};

struct MDFOp {
    __device__ MD_F operator()(MD_F a, MD_F b) {
        if (a.m < b.m) {
            return {b.m, b.d + a.d * __expf(a.m - b.m)};
        } else {
            return {a.m, a.d + b.d * __expf(b.m - a.m)};
        }
    }
};

template <typename T>
__device__ T blockAllReduceSum(T val) {
    __shared__ T shared[32];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    for (int d = 16; d > 0; d /= 2)
        val += __shfl_down_sync(0xffffffff, val, d);

    if (lane == 0) shared[warp] = val;
    __syncthreads();

    val = (warp == 0) ? shared[lane] : 0;
    if (warp == 0)
        for (int d = 16; d > 0; d /= 2)
            val += __shfl_down_sync(0xffffffff, val, d);

    return val;
}

// ---------------------------------------------------
// Kernel
// ---------------------------------------------------
template <int Bc>
__global__ void flashAttentionKernel_v1(
    const float *__restrict__ Q,
    const float *__restrict__ K,
    const float *__restrict__ V,
    float *__restrict__ O,
    float *__restrict__ l,
    float *__restrict__ m,
    const int N, const int M, const int d,
    const float softmax_scale)
{
    // 
    const int qo_offset = (blockIdx.y * gridDim.x) * N * d + blockIdx.x * N * d;   // 第几个 batch_size 的 第 几个 head
    const int kv_offset = (blockIdx.y * gridDim.x) * M * d  + blockIdx.x * M * d;
    const int lm_offset = (blockIdx.y * gridDim.x) * N + blockIdx.x * N;

    extern __shared__ float s_ptr[];
    float *s_Q = s_ptr;
    float *s_K = s_Q + d;
    float *s_V = s_K + Bc * d;
    float *s_S = s_V + Bc * d;

    __shared__ MD_F row_ml_prev;

    for (int i = 0; i < M; i += Bc) {   // 加载 KV Bc 表示每块的大小， M 表示块数
        for (int j = threadIdx.x; j < Bc * d; j += blockDim.x) {
            s_K[j] = K[kv_offset + i * d + j];  // 每个线程处理一个元素，没有跨步
            s_V[j] = V[kv_offset + i * d + j];
        }
        __syncthreads();

        for (int j = 0; j < N; ++j) {    // 加载 Q N 表示 Q 的块数
            for (int k = threadIdx.x; k < d; k += blockDim.x) {
                s_Q[k] = Q[qo_offset + j * d + k];       // 加载一行
            }

            // 读取上一轮，也就是上一块的 m 和 l
            if (threadIdx.x == 0) {   // 只有线程 0 去读共享内存的先前结果。
                row_ml_prev = {m[lm_offset + j], l[lm_offset + j]};   // 只读取某一段
            }
            __syncthreads();

            MD_F row_ml = {-1e20f, 0.0f};
            for (int k = 0; k < Bc; ++k) {
                MD_F tmp_ml = {0.0f, 1.0f};
                for (int x = threadIdx.x; x < d; x += blockDim.x) {
                    tmp_ml.m += s_Q[x] * s_K[k * d + x];
                }
                tmp_ml.m *= softmax_scale;
                __syncthreads();

                tmp_ml.m = blockAllReduceSum<float>(tmp_ml.m);
                row_ml = MDFOp()(row_ml, tmp_ml);
                if (threadIdx.x == 0) {
                    s_S[k] = tmp_ml.m;
                }
                __syncthreads();
            }
            __syncthreads();

            MD_F row_ml_new = MDFOp()(row_ml_prev, row_ml);

            for (int k = threadIdx.x; k < d; k += blockDim.x) {
                float pv = 0.0f;
                for (int x = 0; x < Bc; ++x) {
                    pv += __expf(s_S[x] - row_ml.m) * s_V[x * d + k];
                }
                O[qo_offset + j * d + k] =
                    (row_ml_prev.d * __expf(row_ml_prev.m - row_ml_new.m) * O[qo_offset + j * d + k]
                    + __expf(row_ml.m - row_ml_new.m) * pv) / row_ml_new.d;
            }

            if (threadIdx.x == 0) {
                l[lm_offset + j] = row_ml_new.d;
                m[lm_offset + j] = row_ml_new.m;
            }
            __syncthreads();
        }
        __syncthreads();
    }
}

// ---------------------------------------------------
// 启动函数（你要的调用方式）
// ---------------------------------------------------
void launchFlashAttentionV1(
    float *Q, float *K, float *V,
    float *O, float *l, float *m,
    int batch_size, int num_head,
    int N, int M, int d,
    float softmax_scale, float &kernel_time)
{
    // --------------------------
    // 固定配置
    // --------------------------
    constexpr int Bc = 4;          // KV 分块
    constexpr int BLOCK_SIZE = 128;  // 线程块大小

    // --------------------------
    // Grid 配置（关键！）
    // --------------------------
    dim3 grid(num_head, batch_size);
    dim3 block(BLOCK_SIZE);

    // --------------------------
    // 共享内存
    // --------------------------
    size_t shmem = sizeof(float) * (
        d + Bc*d + Bc*d + Bc
    );

    // --------------------------
    // 启动 kernel
    // --------------------------
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    

    CHECK_CUDA(cudaEventRecord(start));

    flashAttentionKernel_v1<Bc><<<grid, block, shmem>>>(
        Q, K, V, O, l, m,
        N, M, d, softmax_scale
    );

    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&kernel_time, start, stop));

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaGetLastError());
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


// ---------------------------------------------------
// 主函数：完整调用流程
// ---------------------------------------------------
int main() {
    int batch = 32;
    int heads = 12;
    int N = 1024;
    int M = 1024;
    int d = 128;
    float scale = 1.0f / sqrtf(d);

    // 内存大小
    size_t qkv_size = batch * heads * N * d;
    size_t lm_size  = batch * heads * N;

    // CPU 内存
    float *h_Q = (float*)malloc(qkv_size * sizeof(float));
    float *h_K = (float*)malloc(qkv_size * sizeof(float));
    float *h_V = (float*)malloc(qkv_size * sizeof(float));
    float *h_O = (float*)malloc(qkv_size * sizeof(float));
    float *h_l = (float*)malloc(lm_size * sizeof(float));
    float *h_m = (float*)malloc(lm_size * sizeof(float));

    // 初始化
    // 初始化数据
    initial(h_Q, qkv_size);      // 初始化 h_Q
    initial(h_K, qkv_size);      // 初始化 h_K
    initial(h_V, qkv_size);      // 初始化 h_V

    // for (int i = 0; i < qkv_size; i++)
    // {
    //     std::cout << h_O[i] << " " << std::endl;
    // }
    // std::cout << std::endl;

    for (int i = 0; i < lm_size; i++) {
        h_m[i] = -1e20f;
        h_l[i] = 0.0f;
    }

    // GPU 内存
    float *d_Q, *d_K, *d_V, *d_O, *d_l, *d_m;
    CHECK_CUDA(cudaMalloc(&d_Q, qkv_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_K, qkv_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_V, qkv_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_O, qkv_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_l, lm_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_m, lm_size * sizeof(float)));

    // 拷贝
    CHECK_CUDA(cudaMemcpy(d_Q, h_Q, qkv_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K, h_K, qkv_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V, h_V, qkv_size * sizeof(float), cudaMemcpyHostToDevice));
    // CHECK_CUDA(cudaMemcpy(d_O, h_O, qkv_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_l, h_l, lm_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_m, h_m, lm_size * sizeof(float), cudaMemcpyHostToDevice));


        // 预热
    float kerneltime = 0.0f;
    for (int i = 0; i < 10; i++) {
        launchFlashAttentionV1(
            d_Q, d_K, d_V,
            d_O, d_l, d_m,
            batch, heads,
            N, M, d,
            scale, kerneltime
        );
    }

    // --------------------------
    // 调用！
    // --------------------------
    float kernel_time = 0.0f;
    printf("Launching FlashAttention v1...\n");
    launchFlashAttentionV1(
        d_Q, d_K, d_V,
        d_O, d_l, d_m,
        batch, heads,
        N, M, d,
        scale, kernel_time
    );
    printf("Kernel Time: %.4f ms\n", kernel_time);

    // 输出结果
    CHECK_CUDA(cudaMemcpy(h_O, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost));

    // for (int i = 0; i < qkv_size; i++)
    // {
    //     std::cout << h_O[i] << " " << std::endl;
    // }
    // std::cout << std::endl;


    // 释放
    free(h_Q); free(h_K); free(h_V); free(h_O); free(h_l); free(h_m);
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O); cudaFree(d_l); cudaFree(d_m);

    return 0;
}