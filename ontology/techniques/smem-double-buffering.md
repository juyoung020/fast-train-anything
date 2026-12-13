# Two-stage smem buffer with half the threads loading and half computing (`smem-double-buffering`)

- Category: `async-pipelining`
- Bottleneck: `latency-bound`, `memory-bandwidth`
- Repositories: 2

Also known as: Double buffering in shared memory to overlap the next tile load with the current tile compute / Two-stage smem buffer + pipeline split where half the threads load and half compute

## Cases

### [leimao/CUDA-GEMM-Optimization](../../analyses/leimao__CUDA-GEMM-Optimization.md)

- Evidence: [src/06_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access_double_buffered.cu · NUM_PIPELINES{2U}, NUM_THREADS_PER_PIPELINE](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/06_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access_double_buffered.cu)
- Use in training: Hide load latency via warp role specialization on older GPUs without hardware async copy
- Pitfalls: README table has no numbers for this variant — effect unverified
- Pitfalls: Software double buffering without cp.async is weaker than cp.async/TMA versions on Ampere and later

```
constexpr size_t NUM_PIPELINES{2U};
constexpr size_t NUM_THREADS_PER_PIPELINE{NUM_THREADS / NUM_PIPELINES};
__shared__ T B_thread_block_tile[NUM_PIPELINES][BLOCK_TILE_SIZE_K][BLOCK_TILE_SIZE_X];
```

### [siboehm/SGEMM_CUDA](../../analyses/siboehm__SGEMM_CUDA.md)

- Evidence: [src/kernels/11_kernel_double_buffering.cuh · doubleBufferIdx](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/11_kernel_double_buffering.cuh), [src/kernels/12_kernel_double_buffering.cuh · sgemmDoubleBuffering2](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/12_kernel_double_buffering.cuh)
- Effect: claim: Kernel 11 17278.3 GFLOP/s - slower than the warp tile (21779.3); source: README.md; conditions: A6000
- Use in training: Overlap works only with a cp.async/TMA-based multi-stage pipeline - judge manual splitting after measuring
- Pitfalls: Overlapping by splitting threads without cp.async is actually slower (lower than kernel 10 in the README table) - hardware asynchronous copy (cp.async/TMA) is needed

```
bool doubleBufferIdx = threadIdx.x >= (NUM_THREADS / 2);  // half the threads load, half compute
```

