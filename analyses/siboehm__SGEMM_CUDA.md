# siboehm/SGEMM_CUDA analysis

## Overview
An educational repository that optimizes FP32 SGEMM in 12 kernel steps (the code of the blog siboehm.com/articles/22/CUDA-MMM). Each step corresponds to one trick that goes one level down the memory hierarchy. Commit read `5a7dcc5`.

## Speed claims (README, A6000, 4096³ FP32)
| Kernel | GFLOP/s | Relative to cuBLAS |
|---|---|---|
| 1 naive | 309.0 | 1.3% |
| 2 global coalescing | 1986.5 | 8.5% |
| 3 shared-memory cache | 2980.3 | 12.8% |
| 4 1D block tile | 8474.7 | 36.5% |
| 5 2D block tile | 15971.7 | 68.7% |
| 6 vector loads | 18237.3 | 78.4% |
| 9 autotuning | 19721.0 | 84.8% |
| 10 warptile | 21779.3 | 93.7% |
| 11 double buffering (hand split) | 17278.3 | 74.3% |

## Techniques
1. **Three-level tiling** (`10_kernel_warptiling.cuh::wt::processFromSmem`): the block tile BM×BN goes in shared memory, and the warp tile WM×WN and thread tile TM×TN are lifted into registers (regM/regN) for outer-product accumulation. There are TM·TN FMAs per shared-memory load, so arithmetic intensity rises. Steps 4→5 are the biggest leap (2x).
2. **float4 loads + A stored transposed** (`wt::loadFromGmem`): global reads at 128 bits and A written transposed into shared memory so the dot-product loop reads contiguously.
   ```cpp
   const float4 tmp = reinterpret_cast<const float4*>(&A[(innerRowA+offset)*K + innerColA*4])[0];
   As[(innerColA*4+0)*BM + innerRowA + offset] = tmp.x;
   ```
3. **Removing bank conflicts**: step 7 linearizes the Bs store address, step 8 pads 5 columns at the row end (`Bs[BK*(BN+extraCols)]`). Banks computed with `scripts/bank_calc.py`.
4. **Autotuning** (`scripts/kernel_10_autotuner.sh`): from a grid of BK, BM, BN, WM, WN, WNITER, TM, TN and thread count, only combinations that satisfy the constraints are built with constants substituted and measured. A100 and A6000 have separate constants (the optimum differs per device).
5. **Template constants + `__launch_bounds__`**: the result array stays in registers.
6. **Double buffering**: the approach of half the threads loading and half computing was actually slower (anti-pattern). Hardware asynchronous copy is needed.

## Verification and measurement
- Element-wise comparison with cuBLAS results using `runner.cu::verify_matrix` (tolerance 0.01).
- `sgemm.cu` takes a 50-run average with cudaEvent, after one warm-up run.

## Anti-patterns
- The double buffering with a hand-split role (step 11) is 20% slower than the warptile.
- No tensor cores: for real training GEMM, see CUTLASS/Triton.

## Use in training
When writing custom CUDA kernels (small matrices inside a simulation step, a policy's first layer), follow this order: coalescing → shared memory → register tiling → vector loads → bank conflicts → tuning. Check each step with ncu.

## Sources
- https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/README.md
- https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/10_kernel_warptiling.cuh
- https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/8_kernel_bank_extra_col.cuh
- https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/11_kernel_double_buffering.cuh
- https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/scripts/kernel_10_autotuner.sh
- https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/runner.cu
