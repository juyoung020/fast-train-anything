# Reference document: Arm — ACLE, Neon/SVE, Neoverse V2 optimization guide

Sources:
- ACLE specification: https://github.com/ARM-software/acle (record ARM-software__acle.yaml)
- Neoverse V2 Software Optimization Guide: https://developer.arm.com/documentation/109898/latest (a JS-only page, so the body could not be checked directly)
- LLVM scheduling model: llvm/lib/Target/AArch64/AArch64SchedNeoverseV2.td

## Key points
- SVE: predicate registers `whilelt` make loops independent of the vector length and remove tail loops.
- Prefetch: `__pld` / `__pldx(access, level, retention, addr)` specify L1/L2/L3 and the retention policy.
- int8 dot product: `vdotq_s32` (SDOT), `vmmlaq_s32` (SMMLA, 2×8×2 blocks). Requires the i8mm feature.
- Function multiversioning: choose a kernel per feature with `__attribute__((target_version("sve2")))`.
- Neoverse V2 (per the LLVM model): issue width 6, ROB 320, FMLA latency 4, accumulator-forwarding ReadAdvance 2, 4 V pipes.
  - Estimate: about 8 or more independent accumulators are needed to hide the dependency chain.

## Linked techniques
- software-prefetch-distance, sve-predicated-vla-loop, int8-dot-instructions, fma-latency-multi-accumulator, isa-feature-tiered-kernels → ARM-software__acle.yaml
