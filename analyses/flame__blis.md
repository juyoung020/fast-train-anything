# flame/blis

## Overview
GEMM = a five-loop nest around a microkernel + packing. New hardware changes only the microkernel and block sizes. It is the basis of AMD AOCL-BLAS.

## Speed claims
No numbers cited beyond the document graph (Performance.md).

## Techniques
### Five-loop nest (`five-loop-gemm-blocking`)
`config/haswell/bli_cntx_init_haswell.c`: dgemm MR=6, NR=8, MC=72, KC=256, NC=4080 (column order s,d,c,z). jc (NC, L3) → pc (KC) → ic (MC, L2) → jr → ir → kernel. 4 loops parallel (3 for trsm).

### Packing (`gemm-operand-packing`): `docs/KernelsHowTo.md`.

### Register-blocked microkernel (`register-blocked-microkernel`)
```asm
vxorpd( ymm4, ymm4, ymm4)  // vzeroall is expensive
vbroadcastsd(mem(rax, 0*8-128), ymm2)
vfmadd231pd(ymm0, ymm2, ymm4) ; vfmadd231pd(ymm1, ymm2, ymm5)
```
16 ymm registers = 12 accumulators + 2 for B + 2 for A. Uses `-128` offsets so that 8-bit displacements can be encoded (shorter instruction length).

### Analytical cache model (`analytical-cache-blocksize-model`)
`kernels/armsve/3/bli_armsve_utils.c`: of the L1 associativity W, 1 way is for C and the rest is divided A:B = mr:nr to derive kc.

### Unpacked path for small matrices (`small-matrix-no-pack-path`)
If MT/NT/KT is below 201, the sup kernel is used. Directly applicable to small RL MLPs.

### Oversubscription prevention (`thread-oversubscription-guard`)
Threading is off by default, with per-loop thread-count environment variables.

## Use in training
- A policy MLP (batch 64, hidden 256) falls in the sup region: unpacked kernel + 1 thread.
- Keep the product of environment-worker parallelism and BLAS threads from exceeding the core count.

## Sources
- https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/kernels/haswell/3/bli_gemm_haswell_asm_d6x8.c
- https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/config/haswell/bli_cntx_init_haswell.c
- https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/kernels/armsve/3/bli_armsve_utils.c
- https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/docs/Multithreading.md
