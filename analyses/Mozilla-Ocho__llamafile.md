# Mozilla-Ocho/llamafile (tinyBLAS part)

## Overview
Tool for distributing an LLM as a single file. The analysis concentrates on the `llamafile/tinyblas_cpu.h` matrix multiplication.

## Techniques
1. **Packing-free tiled GEMM** (`small-matrix-no-pack-path`): C=AᵀB without packing or malloc, tiles distributed evenly across threads with `duty=(tiles+nth-1)/nth`.
2. **Recursive tile-shape selection** (`register-blocked-microkernel`):
```cpp
switch ((MIN(m - m0, 5) << 4) | MIN(n - n0, 5)) {
case 0x55: gemm<5, 5>(m0, m, n0, n); break;
case 0x22 ...: gemm<2, 2>(m0, m, n0, n); break;
```
Separate versions for 32 and 16 registers.
3. **Ruler-function hierarchical summation** (`pairwise-chunked-accumulation`): CHUNK partial-sum stack + `bsr(step & -step)` merge → error O(log k), same operation count.
4. **Kahan compensation** (`compensated-state-accumulation`): `madder`.
5. **CPUID dispatch** (`isa-feature-tiered-kernels`): `llamafile/sgemm.cpp`.

## Use in training
For long bf16/fp16 sums (large k, long reduction sums), precision is secured with block partial sums + tree merging.

## Sources
- https://github.com/Mozilla-Ocho/llamafile/blob/389ca81d4bdd5bfe0f2be86dfae3a05cb7606cff/llamafile/tinyblas_cpu.h
- https://github.com/Mozilla-Ocho/llamafile/blob/389ca81d4bdd5bfe0f2be86dfae3a05cb7606cff/llamafile/sgemm.cpp
- https://justine.lol/matmul/
