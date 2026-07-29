#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <random>
#include <chrono>
#include <iostream>

#define CHECK_CUDA(err) \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) << " line " << __LINE__ << std::endl; \
        exit(1); \
    }

#define CHECK_CUBLAS(err) \
    if (err != CUBLAS_STATUS_SUCCESS) { \
        std::cerr << "cuBLAS Error: " << err << " line " << __LINE__ << std::endl; \
        exit(1); \
    }

// 批量 Softmax (同时给所有头的 attention score 做 softmax)
// 批量 Softmax (支持 batch + multi-head)
__global__ void batched_softmax_kernel(
    float* attn,
    int seq_len,
    int batch_num_heads,  // batch_size * num_heads
    float scale
) {
    int head_idx = blockIdx.y;
    int row = blockIdx.x;

    if (head_idx >= batch_num_heads || row >= seq_len) return;

    int64_t head_stride = (int64_t)seq_len * seq_len;
    float* row_ptr = attn + (int64_t)head_idx * head_stride + (int64_t)row * seq_len;

    float max_val = -1e9;
    float sum = 0.0f;

    for (int i = 0; i < seq_len; i++) {
        max_val = fmaxf(max_val, row_ptr[i] * scale);
    }
    for (int i = 0; i < seq_len; i++) {
        row_ptr[i] = expf(row_ptr[i] * scale - max_val);
        sum += row_ptr[i];
    }
    for (int i = 0; i < seq_len; i++) {
        row_ptr[i] /= sum;
    }
}

// ======================================================
//  ✅ cuBLAS strided batched 多头注意力
// ======================================================
void multi_head_attention_strided(
    cublasHandle_t handle,
    float* Q,        // [seq_len, num_heads * head_dim]
    float* K,        // [seq_len, num_heads * head_dim]
    float* V,        // [seq_len, num_heads * head_dim]
    float* Out,      // [seq_len, num_heads * head_dim]
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim
) {
    // int d_model = num_heads * head_dim;
    float scale = 1.0f / sqrtf((float)head_dim);

    // 每个头的矩阵内存步长 stride
    int64_t stride_q = seq_len * head_dim;
    int64_t stride_k = seq_len * head_dim;
    int64_t stride_v = seq_len * head_dim;
    int64_t stride_attn = seq_len * seq_len;
    int64_t stride_out = seq_len * head_dim;

    // 批量大小 = 头数
    int batch_count = batch_size * num_heads;

    // 存储所有头的 Q*K^T
    // // 批量注意力矩阵：[batch, nhead, seq, seq]
    float* Attn;
    CHECK_CUDA(cudaMalloc(&Attn, batch_count * stride_attn * sizeof(float)));

    // --------------------------
    // 第一步：批量计算 Q @ K.T
    // cublasSgemmStridedBatched 一次算完所有头！
    // --------------------------
    const float alpha1 = 1.0f;
    const float beta1 = 0.0f;

    CHECK_CUBLAS(cublasSgemmStridedBatched(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,    // K 转置
        seq_len, seq_len, head_dim,  // 单个矩阵维度
        &alpha1,
        K, head_dim, stride_k,
        Q, head_dim, stride_q,
        &beta1,
        Attn, seq_len, stride_attn,
        batch_count
    ));

    // --------------------------
    // 第二步：批量 Softmax
    // --------------------------
    dim3 block(1);
    dim3 grid(seq_len, batch_count);
    batched_softmax_kernel<<<grid, block>>>(Attn, seq_len, batch_count, scale);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    // --------------------------
    // 第三步：批量计算 Attn @ V
    // --------------------------
    const float alpha2 = 1.0f;
    const float beta2 = 0.0f;

    CHECK_CUBLAS(cublasSgemmStridedBatched(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        head_dim, seq_len, seq_len,
        &alpha2,
        V, head_dim, stride_v,
        Attn, seq_len, stride_attn,
        &beta2,
        Out, head_dim, stride_out,
        batch_count
    ));

    CHECK_CUDA(cudaFree(Attn));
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




// 测试
int main() {
    const int batch_size = 32;
    const int seq_len = 1024;
    const int num_heads = 12;
    const int head_dim = 128;
    const int d_model = num_heads * head_dim;

    std::vector<float> h_Q(batch_size * seq_len * d_model, 1.0f);
    std::vector<float> h_K(batch_size * seq_len * d_model, 1.0f);
    std::vector<float> h_V(batch_size * seq_len * d_model, 1.0f);
    std::vector<float> h_Out(batch_size * seq_len * d_model, 0.0f);



    float *d_Q, *d_K, *d_V, *d_Out;
    CHECK_CUDA(cudaMalloc(&d_Q, h_Q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_K, h_K.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_V, h_V.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Out, h_Out.size() * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    // 预热
    for (int i = 0; i < 10; i++) {
        multi_head_attention_strided(
            handle, d_Q, d_K, d_V, d_Out,
            batch_size, seq_len, num_heads, head_dim
        );
    }

    // ✅ 无循环！一次调用算完所有头
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    

    CHECK_CUDA(cudaEventRecord(start));

    float kernel_time;
    multi_head_attention_strided(
        handle, d_Q, d_K, d_V, d_Out,
        batch_size, seq_len, num_heads, head_dim
    );


    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&kernel_time, start, stop));

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaGetLastError());

    printf("kernel time : %.4f ms\n ", kernel_time);

    CHECK_CUDA(cudaMemcpy(h_Out.data(), d_Out, h_Out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::cout << "✅ 批量 strided 多头 Attention 运行成功！第一个值 = " << h_Out[0] << std::endl;

    
    CHECK_CUBLAS(cublasDestroy(handle));
    CHECK_CUDA(cudaFree(d_Q));
    CHECK_CUDA(cudaFree(d_K));
    CHECK_CUDA(cudaFree(d_V));
    CHECK_CUDA(cudaFree(d_Out));

    return 0;
}