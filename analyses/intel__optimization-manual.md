# intel/optimization-manual — Intel optimization manual example code (official, archived)

## Overview
An official repository that builds the examples of the Intel 64/IA-32 Optimization Reference Manual in C and Intel-syntax assembly (GCC/Clang/MSVC) with unit tests attached. Archived in 2024. chap5 (CPU feature checks), chap7 (AoS/SoA shuffles), chap8 (VNNI, convolution), chap15/18 (AVX-512), chap19 (AVX-512 FP16), chap20 (AMX). Manual summary: ref__intel-optimization-manual.md.

## Techniques
- **reciprocal-newton-raphson**: `vrcp14pd` (14 bits) → one NR step with 2 FMAs if needed (26 bits), two steps if more is needed. Separate functions per precision level.
- **masked-tail-handling**: `kmovw k1` + `{k1}{z}` zero masking: a comparison example that breaks the false dependency of merge masking.
- **aos-soa-shuffle-transpose**: SSE shuffle/unpck turns interleaved xyz arrays into SoA (chap7).
- **amx-tile-gemm**: ldtilecfg (7 tiles of 16 rows x 64B), accumulator tiles 2x2 + A 2 + B 1, tileloadd inserted between tdpbssd to reuse A/B. B is pre-rearranged into VNNI layout (chap20 ex22~25).
- **vnni-dot-product**: one vpdpbusd instruction vs 3 conventional instructions.
- **isa-feature-tiered-kernels**: 4 versions of the compression function for scalar/AVX/AVX2/AVX-512 + a cpuid check.

## Verification
Unit tests per example, some with Google Benchmark.

## Use in training
If division and sqrt are hot in CPU simulation, use approximation + NR only to the needed precision, handle terminated entities with masks, and convert AoS state to SoA only at the entrance (the root fix is SoA storage). On Xeon (AMX), run INT8/BF16 policy inference on the tile engine.

## Sources
- https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap18/ex33/double_div_26.s
- https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap18/ex5/mul_zeromask_avx512.s
- https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap20/ex10/amx_interleaved_gemm_ass.s
- https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap7/ex3/swizzling_sse.c
- https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/README.md
