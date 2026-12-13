# OpenMathLib/OpenBLAS

## Overview
Successor of GotoBLAS2. Per-core assembly kernels + a DYNAMIC_ARCH single binary. The default BLAS of NumPy/SciPy.

## Speed claims
No quantitative numbers in the README.

## Techniques
### Block loop + halving (`five-loop-gemm-blocking`)
`driver/level3/level3.c`: if the remaining k is less than twice GEMM_Q, it is halved so that the last block does not become small, and gemm_p is recomputed to keep `l2size=P*Q`.

### Packing-kernel interleaving (`gemm-operand-packing`)
```c
/* First, we have to move data A to L2 cache */
ICOPY_OPERATION(min_l, min_i, a, lda, ls, m_from, sa);
for (jjs...) { OCOPY_OPERATION(...);  KERNEL_OPERATION(...); }
```
As soon as B is packed 3×UNROLL_N columns at a time, the kernel runs → packed data is consumed while it is in L1. 6x for AVX-512.

### bf16 matrix instructions (`matrix-extension-outer-product`)
`kernel/arm64/sbgemm_kernel_8x4_neoversen2_impl.c`: `svbfmmla`. A separate SME2 version.

### DYNAMIC_ARCH (`isa-feature-tiered-kernels`), small-matrix SVE kernel, thread limit (`thread-oversubscription-guard`).

## Measurement
TIMING build: innercost (A packing), outercost (B packing) and kernelcost are separated with `START_RPCC/STOP_RPCC`, a pattern that can be used directly to diagnose the packing share.

## Use in training
`OPENBLAS_NUM_THREADS=1` in worker processes; check the BFMMLA path for bf16 on Arm servers.

## Sources
- https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/driver/level3/level3.c
- https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/kernel/arm64/sbgemm_kernel_8x4_neoversen2_impl.c
