# flame/how-to-optimize-gemm

## Overview
A textbook that shows GotoBLAS/BLIS-style GEMM optimization with 30-odd steps of source (MMult0 → MMult_4x4_15) and comparison graphs.

## Techniques
- 1×4 → 4×4 register blocks, pointer increment, `register` variables, 8 SSE2 `__m128d` accumulators (`register-blocked-microkernel`).
- mc=256, kc=128 blocks (`five-loop-gemm-blocking`).
- PackMatrixA/B (`gemm-operand-packing`).

## Verification and measurement
`compare_matrices.c` for reference comparison, `test_MMult.c` GFLOPS, `figures/compare_*.png` step-by-step comparison: the experimental method itself, "change only one thing at a time and compare the graph with the previous step", is the core.

## Sources
- https://github.com/flame/how-to-optimize-gemm/blob/40b1ec685db23e63ed92f3f60b0fef4cd193455d/src/MMult_4x4_15.c
- https://github.com/flame/how-to-optimize-gemm/wiki
