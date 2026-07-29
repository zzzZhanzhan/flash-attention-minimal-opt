## Flash Attention CUDA 优化思路

Flash Attention Minimal [Link](https://github.com/tspeterkim/flash-attention-minimal) 实现了最小化 Flash Attention。本文以 Flash Attention Minimal 以基准展开 CUDA 优化思路。



### FlashAttention_opt_V1 优化思路

#### 线程配置优化

Fa Minimal 每个线程负责处理一个 (batch, head) 对。

```c++
int Tc = (N + Br - 1) / Bc;    
int Tr = (N + Br - 1) / Br;    
dim3 blockDim(Bc);                   // KV 块大小
dim3 grid(batch_size, num_head);     // batch_size (x) , num_head (y)

//========
int tx = threadIdx.x; 
int bx = blockIdx.x; // batch_id
int by = blockIdx.y; // head_id
```

V1 版本更改 Block 大小

```c++
constexpr int Bc = 4;
constexpr int BLOCK_SIZE = 128;  // 4 Warps

dim3 grid(num_head, batch_size);  // x 维度是 head，提升 L2 局部性
dim3 block(BLOCK_SIZE);
```

128 个线程共同服务同一行 Q。threadIdx.x 不再对应某一行，而是对应行内的某个维度分片。

```c++
// v0: 一个线程算完整点积（128 次循环）
for (int x = 0; x < d; x++) {
    sum += Qi[(tx * d) + x] * Kj[(y * d) + x];
}

// v1: 128 线程各算一段，最后归约
for (int x = threadIdx.x; x < d; x += blockDim.x) {
    tmp_ml.m += s_Q[x] * s_K[k * d + x];
}
tmp_ml.m = blockAllReduceSum<float>(tmp_ml.m);  // 关键！
```

#### 规约优化

使用 `Warp Shuffle` 在 Warp 内的寄存器之间交换数据，不经过 Shared Memory，使得规约延迟更低。

```c++
template <typename T>
__device__ T blockAllReduceSum(T val) {}
```

#### 合并内存访问

合并内存访问：Coalesced Load

```c++
// v0 中，每个线程独立加载自己的元素
Kj[(tx * d) + x] = K[qkv_offset + (tile_size * j) + (tx * d) + x];

// v1 128 个线程依次访问 j, j+128, j+256...，地址连续，形成合并访问（Coalesced Access）
for (int j = threadIdx.x; j < Bc * d; j += blockDim.x) {
    s_K[j] = K[kv_offset + i * d + j];
    s_V[j] = V[kv_offset + i * d + j];
}
```



### FlashAttention_opt_V2 优化思路

#### 并行单元：从 Block 到 Warp

```c++
// V1 计算任务分配，128 线程共同算 1 行 Q
for (int k = threadIdx.x; k < d; k += blockDim.x) {
    s_Q[k] = Q[qo_offset + j * d + k];       // 
}

// V2 一个 Block 4 个 Warps。4 个 Warp 并行推进,每个 warp 独立处理一行
for (int x = lane_id; x < d; x += 32) {
    tmp_ml.m += s_Q[warp_id * d + x] * s_K[k * d + x];
}
tmp_ml.m = warpAllReduce<SumOp, float>(tmp_ml.m);  // 仅 32 线程归约
```

#### Q 加载策略

V1 每次加载一行 Q；V2 采用 Warp 并行计算，那么每次加载 Br 行，复用 Br 次。

```c++
// V1 
for (int j = 0; j < N; ++j) {   // 每次处理 1 行
    // 加载 1 行 Q
    // 128 线程算这 1 行
}

// V2
for (int j = 0; j < N; j += Br) {  // 每次处理 Br=4 行
    // 加载 4 行 Q
    // 4 个 warp 各算 1 行
}
```



### 性能比较

本文所有代码均在 NVIDIA RTX 2080 Ti  + CUDA 11.8 环境下测试。

`batch = 32,heads = 12,Q = 1024,K = 1024,V = 1024,d = 128;`为例性能结果如下，cublas_attn 基于 cuBLAS 实现 Attention。

| V0          | 2626.25ms |
| ----------- | --------- |
| V1          | 699.90ms  |
| V3          | 352.48ms  |
| cuBLAS 版本 | 84.23ms   |

