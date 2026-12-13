# libxsmm/libxsmm

## Overview
A library that generates small GEMMs and elementwise operations as shape-specialized machine code at run time, a TPP reference implementation.

## Scope (README)
About "(M N K)^(1/3) <= 64". No multi-level blocking, and code explodes for large sizes.

## Techniques
- `runtime-jit-asm-kernel`: `src/generator_gemm_avx512_microkernel.c`, `src/generator_gemm_aarch64.c`: m/n block accumulators, fully unrolled.
- `jit-kernel-compile-cache`: `src/libxsmm_main.c` descriptor CRC32 → linear probing of the registry.
- `batch-reduce-gemm`: BRGEMM TPP.
- `software-prefetch-distance`: prefetch control at generation time.

## Use in training
After one dispatch, small products with fixed shapes, such as 6×6 blocks of multibody dynamics, FEM element matrices and small MLP layers, are called repeatedly through a function pointer.

## Sources
- https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/README.md
- https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/src/libxsmm_main.c
- https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/src/generator_gemm_avx512_microkernel.c
