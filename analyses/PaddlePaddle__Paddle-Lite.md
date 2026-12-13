# PaddlePaddle/Paddle-Lite analysis

## Overview
Baidu's lightweight inference engine. Low activity (last in 2026-04). Read mainly the ARM math kernels. Commit `8c07d68`.

## Techniques
1. **GEMM branching by core type** (`lite/backends/arm/math/packed_sgemm.cc`): A53: dedicated 8x12/6x8, A35, A73 and small M: 4x8.
2. **prfm prefetch**: two cache lines for each of 8 rows.
3. **LLC-based N block**, default 512KB.
4. **Activation epilogue** flag_act.

## Anti-patterns
- Comment on a branch avoiding a conflict for a specific customer.

## Sources
- https://github.com/PaddlePaddle/Paddle-Lite/blob/8c07d68f8508b722b903f366dc6a84efb2e086ef/lite/backends/arm/math/packed_sgemm.cc
