# Tencent/ncnn analysis

## Overview
C++ inference framework for mobile and embedded (no dependencies). CPU: ARM NEON (armv7/aarch64, asimdhp fp16, asimddp, i8mm, bf16), x86, RISC-V, LoongArch; GPU: Vulkan compute shaders. Each layer is split into `<layer>_arm.cpp` + per-data-type headers (pack4, fp16s, bf16s, int8). Commit read: `e5cf8b5`.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| No fixed numeric claims in the repository (the benchmark table is user-submitted per device) | benchmark/README.md | Collection of benchncnn results |

## Techniques
1. **elempack layout** (`docs/developer-guide/element-packing.md`, `Option::use_packing_layout`). A 3-dimensional Mat packs the channel axis in groups of 4 (fp32) or 8 (fp16/int8) as one element. One `vld1q_f32` fetches the same pixel of 4 channels, so the FMA along channels is directly SIMD. The remaining channels are zero-padded.
2. **8x12 GEMM microkernel** (`src/layer/arm/gemm_arm.cpp::gemm_transB_packed_tile`). On aarch64, 24 accumulators (`_sum00..._sumb1`) + 2 for A + 3 for B = 29/32 registers. The lane of one B vector is broadcast with `vfmaq_laneq_f32` for an outer-product update, with k hand-unrolled 4 times. The first K tile (k==0) is initialized per bias C broadcast form (scalar, row, column, full), and later tiles continue accumulating from the output buffer.
   ```c
   _sum00 = vfmaq_laneq_f32(_sum00, _pA0, _pB0, 0);
   _sum01 = vfmaq_laneq_f32(_sum01, _pA1, _pB0, 0);
   _sum10 = vfmaq_laneq_f32(_sum10, _pA0, _pB0, 1);
   ```
3. **L2-size-based tiles** (`get_optimal_tile_mnk`). tile = sqrt(L2/3/4B) → M rounded down to a multiple of 8, N of 4, K of 8. K is re-divided evenly by the number of tiles so the last tile is not left small. If K is a single tile, M and N are enlarged again by L2/2/TILE_K. B is pre-packed per (N,K) tile with `#pragma omp parallel for`.
4. **Weight pre-transform** (`Convolution_arm::create_pipeline`). Winograd transform and im2col-GEMM-order packing are done once at load time.
5. **Convolution algorithm selection** (`Convolution_arm::forward`). With 3x3 s1 d1 + 8 or more channels, Winograd; of those, F(6,3) if channels ≤128, otherwise F(4,3), and otherwise F(2,3). 1x1 or `prefer_sgemm` uses im2col-GEMM.
6. **A53/A55 dual-issue scheduling** (`docs/developer-guide/arm-a53-a55-dual-issue.md`). A53: a 128-bit load is split into `ldr d` + `ldr x` + `ins`, one per 3 fmla; no load in the 4th fmla cycle, and a nop if there is no load. A55: dual issue is mostly impossible due to register-port constraints, nops are unnecessary, and unrolling reduces bubbles.
7. **Convention for mixing inline assembly and intrinsics** (`aarch64-mix-assembly-and-intrinsic.md`). Intrinsic variables and asm are mixed with the `"=w"` constraint + `%0.4s`/`%3.s[0]` modifiers: register allocation by the compiler, scheduling by hand.
8. **Vulkan pipeline cache** (`vulkan-pipeline-cache.md`). SPIR-V and the `VkPipelineCache` blob are stored in one file, rejected if the shader, GPU or driver changes.

## Verification and measurement
`tests/test_*.cpp` compares the baseline (naive) output with the optimized path per layer. Repeated-inference min/max/avg with `benchncnn`.

## Anti-patterns
- The NEON kernel-writing guide document has only a table of contents left; the real tricks must be read from the code and the dual-issue document.
- Headers explode from data type × pack × kernel size combinations (convolution_3x3_pack1to8_fp16s.h etc.): hand duplication instead of code generation.

## Use in training
In CPU batch simulation and policy inference, pack the entity axis as float32x4 (elempack), use fixed-block microkernels such as 8x12 for small matrix products, and compute tiles from L2 at run time. For low-cost boards, keep a separate schedule per core type.

## Sources
- https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/layer/arm/gemm_arm.cpp
- https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/layer/arm/convolution_arm.cpp
- https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/docs/developer-guide/element-packing.md
- https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/docs/developer-guide/arm-a53-a55-dual-issue.md
- https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/docs/developer-guide/aarch64-mix-assembly-and-intrinsic.md
- https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/docs/developer-guide/vulkan-pipeline-cache.md
- https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/option.h
