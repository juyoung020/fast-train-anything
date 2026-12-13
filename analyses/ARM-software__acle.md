# ARM-software/acle — Arm C Language Extensions specification (answer key for Neon, SVE and SME intrinsics)

## Overview
A specification rather than code. main/acle.md (about 750KB) holds feature macros, Neon/SVE/SME intrinsic rules, prefetch, and function multiversioning; neon_intrinsics/advsimd.md and tools/intrinsic_db/advsimd.csv are the full tables of Neon intrinsics. relevance partial.

## Techniques
- **software-prefetch-distance**: `__pldx(kind, level, policy, addr)`, `__pldx_range`. May be a no-op.
- **sve-predicated-vla-loop**: tail-free loops using svwhilelt/svptrue predicates; fixed-length SVE types are optional.
- **isa-feature-tiered-kernels**: target_version/target_clones.
- **int8-dot-instructions**: vdot(DOTPROD), vmmla(MATMUL_INT8).
- **fma-latency-multi-accumulator**: in LLVM's Neoverse V2 scheduling model, FMLA latency is 4, there are 4 V pipes, and accumulator forwarding is 2, so 8 or more independent accumulators are needed (estimated calculation).

## Use in training
ARM CPU simulation or edge policy inference on Grace, Graviton and Raspberry Pi: branch on feature macros for dotprod/i8mm/SVE, unroll with 8 accumulators, and use STRM prefetch for streaming data.

## Sources
- https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/main/acle.md
- https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/neon_intrinsics/advsimd.md
- https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/main/design_documents/function-multi-versioning.md
- https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AArch64/AArch64SchedNeoverseV2.td
