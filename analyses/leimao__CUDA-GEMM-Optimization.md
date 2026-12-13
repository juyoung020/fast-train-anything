# leimao/CUDA-GEMM-Optimization — a step-by-step ladder of hierarchical GEMM tiling

## Overview
The companion code of Lei Mao's blog "CUDA Matrix Multiplication Optimization". From V00 (uncoalesced) to V07 (WMMA), one trick is changed per step and measured on an RTX 3090. A version that extends the same ladder as the siboehm blog (recorded separately as siboehm/SGEMM_CUDA) to FP16. It is correct for all sizes and compared against cuBLAS with all_close.

## Speed claims (RTX 3090, 4096³)
| Step | FP32 TFLOPS | FP16 TFLOPS |
|---|---|---|
| cuBLAS | 24.60 | 138.96 |
| V00 uncoalesced | 0.28 | 0.28 |
| V01 coalesced | 1.72 | 1.73 |
| V02 block tile | 2.66 | 2.47 |
| V03 1D thread tile | 8.91 | 8.68 |
| V04 2D thread tile vec | 15.03 | 22.90 |
| V05 transpose+vec | 19.67 | 27.96 |
| V06 warp tile+vec | 20.16 | 28.46 |
| V07 WMMA+vec | - | 55.03 |
The author's note: up to 25% variation per measurement.

## Techniques
1. **coalesced-thread-mapping**: 6.2x from just swapping the x/y indices. Backed by Best Practices Guide 10.2.1 (High Priority).
2. **hierarchical-tiling-block-warp-thread**: block tile in smem, warp tile, thread-tile outer product. All sizes are template constants + static_assert.
3. **vectorized-128bit-loads**: int4 reinterpret + A-tile smem transpose. Counterproductive when the thread tile is small (V03 8.9 → 4.0).
4. **smem-double-buffering**: 2-stage smem + half the threads load and half compute. No numbers in the table.
5. **tensor-core-mma-fragments**: 2x for FP16 with WMMA but only 40% of cuBLAS: an anti-pattern lesson that tensor cores starve without a supply pipeline (cp.async, swizzle, multi-stage).
6. **effective-bandwidth-metric**, **measure-warmup-batch-sync**: profile_utils.cuh.

## Verification
all_close (abs_tol, rel_tol) vs cuBLAS, arbitrary sizes.

## Use in training
When writing small policy-network kernels by hand, the order V01→V04→V06 is a checklist that stacks register and smem reuse.

## Sources
- https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/06_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access_double_buffered.cu
- https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/include/profile_utils.cuh
- https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/README.md
- https://leimao.github.io/article/CUDA-Matrix-Multiplication-Optimization/
