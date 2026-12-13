# salykova/matmul.c — BLAS-level SGEMM in pure C + AVX2 (BLIS structure)

## Overview
Implements the BLIS five-loop nest with C intrinsics and no assembly. The tutorial https://salykova.github.io/matmul-cpu and the tutorial/ folder have headers for the naive → pad → cache → micro → kernel → parallel stages. The README gives only comparison graphs against OpenBLAS and MKL on a Ryzen 9700X and a Core Ultra 265 (no numbers in the text → speed_claims left empty).

## Techniques
1. **register-blocked-microkernel**: a 16x6 kernel. At every k, load 16 A values (2 ymm), broadcast 6 B values one at a time, 12 FMAs. Accumulators 12 + A 2 + B 1 = ymm 15/16.
2. **gemm-operand-packing**: A is rearranged into 16-row panels and B into 6-column panels, contiguous in k order, with zero padding of the tails → the microkernel always computes only a full 16x6.
3. **cache-size-tile-selection**: MC=16·(40/T)·T, NC=6·(800/T)·T, KC=500. KC·16·4B ≈ 32KB (L1), MC·KC targets L2, NC·KC targets L3 (estimated: BLIS convention).
4. **masked-tail-handling**: slice the 16-mr position out of an aligned int8 mask table for maskload/maskstore.
5. **omp-schedule-hybrid-cores**: dynamic for P/E cores, static/auto for AMD.

## Verification
Compared with the naive OpenMP result (test.c).

## Anti-patterns
The packing buffers are global statics → not reentrant.

## Use in training
If you use this structure for the hot matrix multiplications of simulations running on CPU (rigid bodies, circuits, small MLPs), you get register residency even at small sizes without BLAS call overhead. The microkernel size is derived backward from the register count and FMA latency and throughput (ref__agner-fog).

## Sources
- https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/src/kernel.c
- https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/src/matmul.c
- https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/README.md
