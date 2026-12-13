# Pack A once into L2 (ICOPY), pack B in 3*UNROLL_N column slivers (OCOPY) and call the kernel immediately (`gemm-operand-packing`)

- Category: `cache-blocking`
- Bottleneck: `cache-miss`, `memory-bandwidth`, `uncoalesced-access`
- Repositories: 4

Also known as: Copy (pack) A's mc×kc block into mr-row micropanels and B's kc×nc into nr-column micropanels so the microkernel only does unit-stride aligned loads / Pack A once into L2 (ICOPY), pack B finely in 3*UNROLL_N columns (OCOPY) and call the kernel immediately - use the freshly packed B piece while it is in L1 / Rearrange into contiguous buffers with PackMatrixA/PackMatrixB (B packed once and reused) / Repack A and B blocks into contiguous memory in microkernel order, zero-padding the tail

## Cases

### [OpenMathLib/OpenBLAS](../../analyses/OpenMathLib__OpenBLAS.md)

- Evidence: [driver/level3/level3.c · ICOPY_OPERATION / OCOPY_OPERATION / KERNEL_OPERATION (jjs loop)](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/driver/level3/level3.c)
- Use in training: Interleave packing and compute so packed data is consumed straight from cache
- Pitfalls: The AVX-512 kernel peaks at n>=6*UNROLL_N, so the piece size is 6x (comment)
- Pitfalls: bf16 pads k to a multiple of BFLOAT16_ALIGN_K

```
/* First, we have to move data A to L2 cache */
ICOPY_OPERATION(min_l, min_i, a, lda, ls, m_from, sa);
for(jjs = js; jjs < js + min_j; jjs += min_jj){
  if (min_jj >= 3*GEMM_UNROLL_N) min_jj = 3*GEMM_UNROLL_N;
  OCOPY_OPERATION(min_l, min_jj, b, ldb, ls, jjs, sb + ...);
  KERNEL_OPERATION(min_i, min_jj, min_l, alpha, sa, sb + ..., c, ldc, m_from, jjs);
```

### [flame/blis](../../analyses/flame__blis.md)

- Evidence: [docs/KernelsHowTo.md · packm / gemm microkernel contract](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/docs/KernelsHowTo.md)
- Use in training: Inference/training forward passes that repeatedly multiply the same weights amortize cost by packing once (weight prepacking)
- Pitfalls: For small matrices packing costs more than compute → sup path

### [flame/how-to-optimize-gemm](../../analyses/flame__how-to-optimize-gemm.md)

- Evidence: [src/MMult_4x4_15.c · PackMatrixA / PackMatrixB](https://github.com/flame/how-to-optimize-gemm/blob/40b1ec685db23e63ed92f3f60b0fef4cd193455d/src/MMult_4x4_15.c)
- Use in training: Measure step by step how packing reduces TLB and cache conflicts

### [salykova/matmul.c](../../analyses/salykova__matmul.c.md)

- Evidence: [src/matmul.c · pack_panelA / pack_blockA / pack_panelB / pack_blockB](https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/src/matmul.c)
- Use in training: Pack repeatedly used weights only once (offline rearrangement) and reuse every step
- Pitfalls: The static array blockA_packed[MC*KC] is 64B aligned - not thread-safe (global)
- Pitfalls: Packing itself is also OpenMP-parallel

```
for (int p = 0; p < kc; p++) {
    for (int i = 0; i < mr; i++) *blockA_packed++ = A[p * M + i];
    for (int i = mr; i < 16; i++) *blockA_packed++ = 0;
}
```

