# ml-explore/mlx analysis

## Overview
An array framework for Apple silicon. Lazy evaluation, function transforms (grad, vmap, compile), unified memory, Metal "steel" GEMM and quantization kernels. Commit `245dac1`.

## Speed claims
No fixed numbers in the repository.

## Techniques
1. **GEMM tile table per device and shape** (`mlx/backend/metal/matmul.cpp::GEMM_TPARAM_MACRO`). (bm,bn,bk,wm,wn) are chosen by small (g/p) or large (d) device, nt/nn, fp32/half, M·N·batch ≥ 2^20, and K length.
2. **Block swizzle**: regrids with `swizzle_log` (0~2).
3. **split-K** (`steel_gemm_splitk_axpby`). Number of pieces = clamp(next_pow2(tk/(tm·tn)), 2, 32).
4. **Low-bit qdot** (`kernels/quantized.h::load_vector/qdot`). The input is pre-divided by 1/4, 1/16 …, and the weight bytes only get masked (no shift). Result = scale·accum + sum(x)·bias. Templates for 1~8 bits (including 3, 5, 6 bits).
   ```metal
   accum += (x_thread[4*i] * (w[i] & 0x03) + x_thread[4*i+1] * (w[i] & 0x0c) + ...);
   return scale * accum + sum * bias;
   ```
5. **Lazy-evaluation eval interval** (`docs/src/usage/lazy_evaluation.rst`).
6. **compile fusion + cache** (`docs/src/usage/compile.rst`).
7. **Caching allocator** (`allocator.cpp::MetalAllocator::malloc`): page aligned, reuse per size, block_limit = min(1.5× recommended working set, 0.95× memory).

## Anti-patterns
- Swizzle TODO (untuned per device).

## Sources
- https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/matmul.cpp
- https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/kernels/quantized.h
- https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/allocator.cpp
- https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/docs/src/usage/lazy_evaluation.rst
- https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/docs/src/usage/compile.rst
