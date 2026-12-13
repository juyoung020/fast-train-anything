# GotoBLAS/BLIS five-loop nest: jc(nc (`five-loop-gemm-blocking`)

- Category: `cache-blocking`
- Bottleneck: `cache-miss`, `load-imbalance`, `memory-bandwidth`
- Repositories: 3

Also known as: Block with mc=256, kc=128 to keep the A block in L2 / GotoBLAS/BLIS five loops — jc(nc, L3) → pc(kc, L1/L2) → ic(mc, L2) → jr(nr) → ir(mr) → microkernel, with four loops eligible for thread parallelism / level3 driver - js(GEMM_R) -> ls(GEMM_Q) -> is(GEMM_P), halve the block when the remaining size is under 2x the block to avoid last-block imbalance

## Cases

### [OpenMathLib/OpenBLAS](../../analyses/OpenMathLib__OpenBLAS.md)

- Evidence: [driver/level3/level3.c · GEMM_P / GEMM_Q / GEMM_R loops](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/driver/level3/level3.c)
- Use in training: Splitting the remaining size in half at block boundaries removes the efficiency loss from a tiny last piece
- Pitfalls: When kc shrinks grow mc (gemm_p) to keep L2 usage (l2size=P*Q) constant

```
if (min_l >= GEMM_Q * 2) { min_l = GEMM_Q; }
else { if (min_l > GEMM_Q) {
    min_l = ((min_l / 2 + GEMM_UNROLL_M - 1)/GEMM_UNROLL_M) * GEMM_UNROLL_M; }
  gemm_p = ((l2size / min_l + GEMM_UNROLL_M - 1)/GEMM_UNROLL_M) * GEMM_UNROLL_M;
  while (gemm_p * min_l > l2size) gemm_p -= GEMM_UNROLL_M; }
```

### [flame/blis](../../analyses/flame__blis.md)

- Evidence: [docs/Multithreading.md · five loops around the microkernel (IPDPS'14)](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/docs/Multithreading.md), [config/haswell/bli_cntx_init_haswell.c · bli_blksz_init_easy(BLIS_MC/KC/NC)](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/config/haswell/bli_cntx_init_haswell.c)
- Use in training: Baseline block structure when hand-writing CPU GEMM — swap only the microkernel per ISA
- Pitfalls: trsm can parallelize only 3 of the 5 loops due to inter-iteration dependencies (docs)
- Pitfalls: Block sizes are set separately per s/d/c/z datatype (column order above)

```
bli_blksz_init_easy( &blkszs[ BLIS_MR ],     6,     6,     3,     3 );
bli_blksz_init_easy( &blkszs[ BLIS_NR ],    16,     8,     8,     4 );
bli_blksz_init_easy( &blkszs[ BLIS_MC ],   168,    72,    75,   192 );
bli_blksz_init_easy( &blkszs[ BLIS_KC ],   256,   256,   256,   256 );
bli_blksz_init_easy( &blkszs[ BLIS_NC ],  4080,  4080,  4080,  4080 );
```

### [flame/how-to-optimize-gemm](../../analyses/flame__how-to-optimize-gemm.md)

- Evidence: [src/MMult_4x4_15.c · #define mc 256 / #define kc 128](https://github.com/flame/how-to-optimize-gemm/blob/40b1ec685db23e63ed92f3f60b0fef4cd193455d/src/MMult_4x4_15.c)
- Use in training: Experiment design that confirms the 'performance collapse on large matrices' with before/after blocking graphs

