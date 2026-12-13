# Reference document: How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance (Simon Boehm)

Source: https://siboehm.com/articles/22/CUDA-MMM (code record: siboehm__SGEMM_CUDA.yaml, region 01)

## Step-by-step numbers (A6000, 4092², FP32 GFLOPS, relative to cuBLAS in parentheses)
1. naive 309 (1.3 %)
2. Global-memory coalescing 1986. Bandwidth 15 → 110 GB/s. Map threadIdx.x to consecutive columns.
3. smem cache blocking 2980. 37 registers, occupancy 66 %, MIO stalls dominate.
4. 1D block tiling 8475 (BM=BN=64, BK=8, TM=8). A thread takes on several outputs, so more work per smem load.
5. 2D block tiling 15972 (128/8/8). Register outer product.
6. Vectorization 18237. Storing As transposed makes it readable with LDS.128. Global uses float4.
9. Autotuning 19721. Optimal 128/128/16/8/8 on A6000, 64/64/16/4/4 on A100: it differs per GPU.
10. Warptiling 21779 (93.7 %). Warp-level tiles improve register-cache locality.
- Block swizzling did not help because the L2 hit rate was already about 80 %.

## Linked techniques
- coalesced-thread-mapping, hierarchical-tiling-block-warp-thread, vectorized-128bit-loads → leimao__CUDA-GEMM-Optimization.yaml
