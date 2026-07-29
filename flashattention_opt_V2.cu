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
// 必需的结构体 & 操作符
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

struct SumOp {
    __device__ float operator()(float a, float b) { return a + b; }
};

template <typename Op, typename T>
__device__ T warpAllReduce(T val) {
    for (int d = 16; d > 0; d /= 2)
        val += __shfl_down_sync(0xffffffff, val, d);
    return val;
}

// ---------------------------------------------------
// 你的 V2 Kernel
// ---------------------------------------------------
/**
    * grid( num_head, batch_size )
    * block( BLOCK_SIZE )
    * Q\O: [batch_size, num_head, N, d]
    * K\V: [batch_size, num_head, M, d]
    * l: [batch_size, num_head, N, 1]
    * m: [batch_size, num_head, N, 1]
    */
template <int Bc, int Br>
__global__ void flashAttentionKernel_v2(const float *__restrict__ Q, const float *__restrict__ K, const float *__restrict__ V,
                                        float *__restrict__ O, float *__restrict__ l, float *__restrict__ m,
                                        const int N, const int M, const int d, const float softmax_scale)
{
    const int qo_offset = (blockIdx.y * gridDim.x + blockIdx.x) * N * d;
    const int kv_offset = (blockIdx.y * gridDim.x + blockIdx.x) * M * d;
    const int lm_offset = (blockIdx.y * gridDim.x + blockIdx.x) * N;
 
    extern __shared__ float s_ptr[];
    float *s_Q = s_ptr;        // [Br, d]
    float *s_K = s_Q + Br * d; // [Bc, d]
    float *s_V = s_K + Bc * d; // [Bc, d]
    float *s_S = s_V + Bc * d; // [Br, Bc]

    __shared__ MD_F row_ml_prev[Br];

    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x & 31;

    // 对 K|V 在 M 维度分组，每组长度为 Bc，共分为 Tc 组
    for (int i = 0; i < M; i += Bc)
    {
        // 加载 [Bc, d] 数据到 s_K 和 s_Vs_V
        for (int j = threadIdx.x; j < Bc * d; j += blockDim.x)
        {
            s_K[j] = K[kv_offset + i * d + j];
            s_V[j] = V[kv_offset + i * d + j];
        }
        __syncthreads();

        // 遍历 Q 的 N 列，每次处理一列
        for (int j = 0; j < N; j += Br)
        {
            // 加载 Br 行数据到 s_Q
            for (int k = threadIdx.x; k < Br * d; k += blockDim.x)
            {
                s_Q[k] = Q[qo_offset + j * d + k];
            }
            // 上一个 Bc 组结束时每行的 m 和 l
            if (threadIdx.x < Br)
            {
                row_ml_prev[threadIdx.x] = {m[lm_offset + j + threadIdx.x], l[lm_offset + j + threadIdx.x]};
            }
            __syncthreads();

            // 存储当前 warp 对应的第 j+warp_id 行的 l 和 m
            MD_F row_ml = {-1e20f, 0.0f};
            // 遍历 K^T 的 Bc 列
            #pragma unroll
            for (int k = 0; k < Bc; ++k)
            {
                MD_F tmp_ml = {0.0f, 1.0f};
                // 计算 QK^T
                for (int x = lane_id; x < d; x += 32)
                {
                    tmp_ml.m += s_Q[warp_id * d + x] * s_K[k * d + x];
                }
                tmp_ml.m *= softmax_scale;
                __syncwarp();

                // 存储第 j 行的 Q 向量与第 k 列的 s_K 向量的内积, QK^T 矩阵当前第 j 列的值
                tmp_ml.m = warpAllReduce<SumOp, float>(tmp_ml.m);
                if (lane_id == 0)
                {
                    s_S[warp_id * Bc + k] = tmp_ml.m;
                }
                row_ml = MDFOp()(row_ml, tmp_ml);
            }
            __syncthreads();

            MD_F row_ml_new = MDFOp()(row_ml_prev[warp_id], row_ml);

            // 遍历矩阵 O 的 d 维度，O = softmax(QK^T)V
            for (int k = lane_id; k < d; k += 32)
            {
                float pv = 0.0f;
                #pragma unroll
                for (int x = 0; x < Bc; ++x)
                {
                    pv += __expf(s_S[warp_id * Bc + x] - row_ml.m) * s_V[x * d + k];
                }
                // 更新 O 矩阵
                O[qo_offset + (j + warp_id) * d + k] = 1.0f / row_ml_new.d * (row_ml_prev[warp_id].d * __expf(row_ml_prev[warp_id].m - row_ml_new.m) * O[qo_offset + (j + warp_id) * d + k] + __expf(row_ml.m - row_ml_new.m) * pv);
            }

            // 写入当前 Bc 组的 l 和 m
            if (lane_id == 0)
            {
                l[lm_offset + j + warp_id] = row_ml_new.d;
                m[lm_offset + j + warp_id] = row_ml_new.m;
            }
            __syncthreads();
        }
        // __syncthreads();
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



// ---------------------------------------------------
// 启动函数（和 v1 结构完全一致）
// ---------------------------------------------------
void launchFlashAttentionV2(
    float *Q, float *K, float *V,
    float *O, float *l, float *m,
    int batch_size, int num_head,
    int N, int M, int d,
    float softmax_scale, float& kernel_time)
{
    // ------------------ 模板参数 ------------------
    constexpr int Bc = 4;
    constexpr int Br = 4;

    // ------------------ 线程配置 ------------------
    dim3 grid(num_head, batch_size);  
    dim3 block(Br * 32);  // 

    // ------------------ 共享内存大小 ------------------
    size_t shmem_size = sizeof(float) * (
        Br * d +   // s_Q
        Bc * d +   // s_K
        Bc * d +   // s_V
        Br * Bc    // s_S
    );

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    

    CHECK_CUDA(cudaEventRecord(start));

    // ------------------ 启动 Kernel ------------------
    flashAttentionKernel_v2<Bc, Br><<<grid, block, shmem_size>>>(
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

// ---------------------------------------------------
// 主函数（和 v1 完全一样）
// ---------------------------------------------------
int main() {
    int batch = 32;
    int heads = 12;
    int N = 1024;
    int M = 1024;
    int d = 128;
    float scale = 1.0f / sqrtf(d);

    size_t qkv_size = batch * heads * N * d;
    size_t lm_size = batch * heads * N;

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
        launchFlashAttentionV2(
            d_Q, d_K, d_V,
            d_O, d_l, d_m,
            batch, heads,
            N, M, d,
            scale, kerneltime
        );
    }

    // 运行
    float kernel_time = 0.0f;
    printf("Running FlashAttention V2...\n");
    launchFlashAttentionV2(
        d_Q, d_K, d_V,
        d_O, d_l, d_m,
        batch, heads,
        N, M, d,
        scale, kernel_time
    );
    printf("Kernel Time: %.4f ms\n", kernel_time);

    // 结果
    CHECK_CUDA(cudaMemcpy(h_O, d_O, qkv_size * sizeof(float), cudaMemcpyDeviceToHost));
    // printf("========================================================");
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