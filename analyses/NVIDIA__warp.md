# NVIDIA/warp — Python→CUDA kernel framework for simulation

## Overview
`@wp.kernel` Python functions are code-generated into C++/CUDA → NVRTC/clang JIT. Automatic differentiation (backward kernel generation), hashed kernel cache, BVH, hashgrid and mesh queries, tile API (block cooperation: matmul, Cholesky, LDLT, LU, FFT, scan, radix sort), CUDA graphs and conditional nodes. MuJoCo Warp and Newton run on top of it.

## Speed claims
No numbers in the repository code (ASV benchmark results are outside the repository).

## Techniques
### 1. Register-blocked outer-product GEMM (register-blocked-microkernel)
`tile_matmul.h::scalar_matmul`:
```cpp
constexpr int BM = (blocks_8x4 >= min_blocks_75) ? 8 : (blocks_4x4 >= min_blocks_75) ? 4
                 : (blocks_4x2 >= min_blocks_75) ? 4 : (blocks_2x2 >= min_blocks_full) ? 2 : 1;
T sum[BM][BN];                    // accumulator registers
if constexpr (K <= 32) { /* fully unrolled */ }
sum[si][sj] = muladd<T>(a_reg[si], b_reg[sj], sum[si][sj]);
```
- Shapes of 4×2 or larger with arithmetic intensity (FMA per load) ≥1.33 are allowed down to 75% thread utilization; 2×2 and 1×1 require 100%.
- Row and column offsets are precomputed outside the K loop, `__restrict__`, and when aligned the boundary check `if constexpr` is removed.
- Comment: for small tiles it can be faster than cuBLASDx (no LTO or launch-preparation cost); benchmark the crossover yourself.

### 2. Conditions for 128-bit vector copy (vectorized-128bit-loads)
The float4 path is used only when the last-axis bytes % 16 == 0, the global address is 16B aligned and the outer stride is a multiple of 16B.

### 3. Deterministic atomic mode (deterministic-atomics-scatter-sort)
- Pattern A (accumulation, return value unused, float): scatter → sort → reduction.
- Pattern B (counter allocation, return value used): record → sort → scan → 2-pass execution.
- Integer accumulation stays as is (already deterministic, zero overhead). Two levels: RUN_TO_RUN / GPU_TO_GPU.

### 4. Kernel decorator options
`launch_bounds`, `cuda_max_registers` (`__maxnreg__`, CUDA 12.4+), `enable_cuda_smem_spilling` (CUDA 13+), `cluster_dim` (Hopper), `enable_backward=False`, `grid_stride`, module `fast_math` and `max_unroll`.

### 5. CUDA graph
`ScopedCapture` / `capture_launch`, `capture_while` and `capture_if` device conditional nodes (used by the MuJoCo Warp solver).

## Use in training
- Small neural networks inside simulation kernels: register-blocked GEMM.
- Deterministic mode on when debugging reproducibility, off when measuring performance.
- Rollout kernels that are not differentiated use `enable_backward=False`.

## Anti-patterns
- The tile feature list itself marks that cp.async pipelines and TMA are not there yet → large GEMMs belong on the libmathdx path.

## Sources
- https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/native/tile_matmul.h
- https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/native/tile.h
- https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py
- https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/design/deterministic-execution.md
