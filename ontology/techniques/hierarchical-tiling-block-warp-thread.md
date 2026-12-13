# Three-level tiling: block tile (smem) → warp tile → thread tile (register outer product) (`hierarchical-tiling-block-warp-thread`)

- Category: `cache-blocking`
- Bottleneck: `instruction-throughput`, `memory-bandwidth`, `tensor-core-underuse`
- Repositories: 3

Also known as: CTA -> warp -> MMA instruction hierarchical tile loop (1 mainloop iteration = 1 stage) / Three-level block, warp and thread tiling with register outer-product accumulation / Three-level tiling - block tile (smem) -> warp tile -> thread tile (register outer product)

## Cases

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- Evidence: [media/docs/cpp/efficient_gemm.md · Hierarchical Structure](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/efficient_gemm.md)
- Use in training: When hand-writing or tuning training GEMMs, explain and choose CTA tile, warp tile and MMA shape with this hierarchy
- Pitfalls: Accumulators take more than half the thread registers so occupancy is low -> latency is hidden by software pipelining (docs)

```
for cta_k ...            // "GEMM mainloop" - no unrolling, one iteration = one "stage"
  for warp_n, warp_m ...
    for warp_k ...       // fully unroll across CtaTileK
      for mma_k, mma_n, mma_m: mma_instruction(d, a, b, c);
```

### [leimao/CUDA-GEMM-Optimization](../../analyses/leimao__CUDA-GEMM-Optimization.md)

- Evidence: [src/06_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access.cu · compute_thread_tile_results / process_data_from_shared_memory_using_register_file_vectorized](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/06_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access.cu)
- Effect: claim: V02 2.66 → V04 13.0 → V06 vec 20.2 TFLOPS; source: README.md; conditions: RTX 3090 FP32
- Use in training: Framework for stacking smem and register reuse step by step when hand-writing batched GEMMs for policy nets
- Pitfalls: All tile sizes are template args with static_assert divisibility checks — runtime sizes would spill register arrays to local memory

```
for (k_i = 0; k_i < BLOCK_TILE_SIZE_K; ++k_i) {
  load_..._to_register_file_vectorized(A_thread_block_tile_transposed[k_i], A_vals, ...);
  load_..._to_register_file_vectorized(B_thread_block_tile[k_i], B_vals, ...);
  compute_thread_tile_results(A_vals, B_vals, C_thread_results); // accumulate outer product
}
```

### [siboehm/SGEMM_CUDA](../../analyses/siboehm__SGEMM_CUDA.md)

- Evidence: [src/kernels/10_kernel_warptiling.cuh · wt::processFromSmem](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/10_kernel_warptiling.cuh), [src/kernels/5_kernel_2D_blocktiling.cuh · sgemm2DBlocktiling](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/5_kernel_2D_blocktiling.cuh)
- Effect: claim: 1D block tile 8474.7 -> 2D 15971.7 -> warp tile 21779.3 GFLOP/s; source: README.md; conditions: A6000, 4096^3 FP32
- Use in training: When hand-writing small policy-MLP GEMMs or sim matrix ops, raise the reuse factor with block -> warp -> thread tiles
- Pitfalls: If the per-thread result TM*TN is large, register pressure lowers occupancy - check the register count with ncu
- Pitfalls: Violating the warp-tile size conditions ((BN/WN)*(BM/WM)==NUM_WARPS, etc.) gives wrong results

```
for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
  for (i < TM) regM[wSubRowIdx*TM+i] = As[(dotIdx*BM)+warpRow*WM+wSubRowIdx*WSUBM+threadRowInWarp*TM+i];
  for (i < TN) regN[wSubColIdx*TN+i] = Bs[(dotIdx*BN)+warpCol*WN+wSubColIdx*WSUBN+threadColInWarp*TN+i];
  threadResults[...] += regM[...] * regN[...];   // TMxTN outer product, TM*TN FMAs per shared-memory read
```

