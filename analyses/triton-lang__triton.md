# triton-lang/triton analysis

## Overview
A block (tile)-level Python DSL + MLIR compiler. The user writes only the block sizes and `tl.dot`/`tl.load`, and the compiler does thread mapping, coalescing, shared-memory swizzling, cp.async/TMA pipelines, mma/wgmma/tcgen05 selection and warp specialization. The foundation of training kernels such as PyTorch Inductor, Liger, FLA and Unsloth. Commit read `04c0c16`.

## Speed claims
No fixed numbers in the repository text (the tutorials generate graphs against cuBLAS at run time).

## Techniques
1. **Group rasterization** (`tutorials/03-matrix-multiplication.py`): traverse column-wise within a group of `GROUP_SIZE_M` rows → L2 reuse.
2. **Autotuner** (`runtime/autotuner.py`): Config (BLOCK_*, num_warps, num_stages) candidates, `key` per-shape cache, `prune_configs_by` (perf_model/top_k/early_config_prune), `restore_value`/`reset_to_zero` for in-place kernels, `cache_results` disk cache.
3. **FlashAttention tutorial** (`tutorials/06-fused-attention.py::_attn_fwd_inner`):
   ```python
   m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
   qk = qk * qk_scale - m_ij[:, None]
   p = tl.math.exp2(qk)             # qk_scale = sm_scale * 1.44269504
   alpha = tl.math.exp2(m_i - m_ij)
   acc = acc * alpha[:, None]
   acc = tl.dot(p.to(dtype), v, acc)
   ```
   The causal mask applies only to diagonal blocks (STAGE 2), and the rest take a mask-free path. On Blackwell, the acc rescale is halved (split/join) to ease register pressure. TensorDescriptor (TMA) loads, FP8 output path.
4. **Occupancy-based persistent grid** (`tutorials/02-fused-softmax.py`): get `n_regs` with `kernel.warmup()` and `occupancy = NUM_REGS // (n_regs*32*num_warps)`, take the min with the smem limit, grid = SM × occupancy, and the row loop is `tl.range(..., num_stages=)`.
5. **Two-stage partial sums** (`tutorials/05-layer-norm.py`): dW/db are accumulated into a `row % GROUP_SIZE_M` buffer with a `atomic_cas` lock, and a second kernel makes the final sum.
6. **Compiler passes**: `Coalesce.cpp` (128-bit/element-width vectorization), `Pipeliner/*` (software pipelining, WGMMA and TMA-store pipelines), `WarpSpecialization/*` (automatic partitioning), `AccelerateMatmul.cpp` (MMA version selection), `RemoveLayoutConversions.cpp`, `F32DotTC.cpp` (decomposing an FP32 dot into e.g. 3 TF32 passes).
7. **Automatic split-K decision** (`triton_kernels/.../opt_flags_nvidia.py::compute_split_k`): `n_sms // grid_size`, avoiding small K.
8. **Roofline tool** (`triton_kernels/roofline.py`): the sum of useful FLOPs and bytes from a proton profile / total time.

## Verification and measurement
- `testing.do_bench`: estimate the time with 5 runs → decide warm-up and iteration counts, **L2 flush every iteration**, mean/median/quantiles. `do_bench_cudagraph` unrolls n_repeat runs into one graph (GC off).
- Unit tests (python/test/unit), MLIR lit tests (test/).

## Anti-patterns
- Tuning an in-place kernel without restore_value → corrupted results.
- Putting a variable length directly into the autotune key makes re-tuning explode during training → bucketize.
- Lock-based partial sums have a non-deterministic FP summation order.

## Use in training
Fuse elementwise/rowwise kernels such as rewards, observation normalization and losses with Triton, use block size, num_warps and num_stages as autotune axes, and measure with do_bench (L2 flush).

## Sources
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/03-matrix-multiplication.py
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/06-fused-attention.py
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/02-fused-softmax.py
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/05-layer-norm.py
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton/runtime/autotuner.py
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton/testing.py
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/lib/Dialect/TritonGPU/Transforms/Coalesce.cpp
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton_kernels/triton_kernels/roofline.py
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton_kernels/triton_kernels/matmul_details/opt_flags_details/opt_flags_nvidia.py
