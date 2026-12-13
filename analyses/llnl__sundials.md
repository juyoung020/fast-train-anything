# llnl/sundials

## Overview
LLNL's integrator and nonlinear solver suite. Apart from the algorithms (variable-order BDF/ARK), the code that polishes GPU execution in the NVector layer is material for speeding up GPU simulation.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None | - | Benchmark code only |

## Techniques
1. **Integrator vector-operation fusion**: `src/cvode/cvode_fused_gpu.cpp` (4 weight-computation operations → 1 kernel).
2. **Multiple dot products in 1 kernel and 1 synchronization**: `src/nvector/cuda/nvector_cuda.cu::N_VDotProdMulti_Cuda`.
3. **Pinned reduction buffer reuse**: `InitializeReductionBuffer`.
4. **Block-diagonal batched QR**: `sunlinsol/cusolversp/sunlinsol_cusolversp_batchqr.cu`.
5. **Lazy Jacobian reuse**: `cvode_impl.h` MSBP 20, `cvode_ls.c` msbj and dgmax.
6. **Swappable vector backends**: `src/nvector/*`.

## Verification and measurement
- Regression tests, `benchmarks/nvector/cuda` vector-operation benchmark.

## Anti-patterns
- Fusion is off by default.

## Sources
- https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/cvode/cvode_fused_gpu.cpp
- https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/nvector/cuda/nvector_cuda.cu
- https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/sunlinsol/cusolversp/sunlinsol_cusolversp_batchqr.cu
- https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/cvode/cvode_impl.h
