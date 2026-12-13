# fla-org/flash-linear-attention analysis

## Overview
Triton kernels for recurrent sequence models such as linear attention and the gated delta rule. A practical implementation of chunk-parallel algorithms. Commit read `761f54e`.

## Techniques
1. **Chunk-state kernel** (`fla/ops/common/chunk_h.py::chunk_fwd_kernel_h`): h[BK,BV] in FP32 registers, per chunk `h *= exp2(g_last)`, `v *= exp2(g_last - g)`, `h += K^T V` (tl.dot). h is stored only at BS intervals.
2. **Variable length**: bos/eos with `cu_seqlens`, no padding. Passing `cu_seqlens_cpu` avoids host synchronization.
3. **Preprocessing cache**: reuse chunk indices with `@tensor_cache`.
4. **Avoiding recompilation**: `do_not_specialize=['T']`, optional features are `@triton.heuristics` constexpr.
5. **autotune key** excludes T.

## Verification
`tests/ops` compares against the naive recurrent reference.

## Anti-patterns
- NaN from partial-chunk decay exponent overflow: `tl.where` mask.

## Use in training
Variable-length episode training: packing + cu_seqlens, exclude the length argument from specialization, and cache metadata once per step. Decaying recurrences become chunked matrix products.

## Sources
- https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/common/chunk_h.py
- https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/utils/index.py
