# sup (small/unpacked) path: if any of m,n,k is below the threshold (MT/NT/KT=201), skip packing and use a dedicated kernel on the original strides (`small-matrix-no-pack-path`)

- Category: `cache-blocking`
- Bottleneck: `launch-overhead`, `memory-roundtrip`, `preprocessing-cost`
- Repositories: 3

Also known as: Compute RM×RN tiles directly from the original matrices with no packing, cache fill or malloc (assumes contiguous C = Aᵀ·B layout), distribute tiles evenly to threads in duty units / SVE small-matrix dedicated sgemm_small_kernel_{nn,nt,tn} - compute directly without packing / sup (small/unpacked) path — dedicated kernels that skip packing and compute directly on original strides if any of m,n,k is below threshold (MT/NT/KT=201)

## Cases

### [Mozilla-Ocho/llamafile](../../analyses/Mozilla-Ocho__llamafile.md)

- Evidence: [llamafile/tinyblas_cpu.h · tinyBLAS::gemm<RM, RN> (duty = (tiles + nth - 1) / nth)](https://github.com/Mozilla-Ocho/llamafile/blob/389ca81d4bdd5bfe0f2be86dfae3a05cb7606cff/llamafile/tinyblas_cpu.h)
- Use in training: Skip packing when A is already row-contiguous (Aᵀ), as in the weight-row × activation product of LLM/policy inference
- Pitfalls: Worse than blocked
- Pitfalls: packed BLAS for large matrices that exceed cache (header-comment assumption - matrices fit in cache)

```
long tiles = xtiles * ytiles;
long duty = (tiles + nth - 1) / nth;
long start = duty * ith;
...
Cv[j][i] = madd(load<V>(INDEX(A, lda, ii + i, chunk + l)),
                load<V>(INDEX(B, ldb, jj + j, chunk + l)), Cv[j][i]);
```

### [OpenMathLib/OpenBLAS](../../analyses/OpenMathLib__OpenBLAS.md)

- Evidence: [kernel/arm64/sgemm_small_kernel_nn_sve.c · sgemm_small_kernel_nn](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/kernel/arm64/sgemm_small_kernel_nn_sve.c)
- Use in training: Small policy-network GEMM

### [flame/blis](../../analyses/flame__blis.md)

- Evidence: [config/haswell/bli_cntx_init_haswell.c · BLIS_MT / BLIS_NT / BLIS_KT = 201, BLIS_MR_SUP](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/config/haswell/bli_cntx_init_haswell.c), [kernels/haswell/3/sup/bli_gemmsup_rd_haswell_asm_d6x8m.c · gemmsup rd kernel](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/kernels/haswell/3/sup/bli_gemmsup_rd_haswell_asm_d6x8m.c), [docs/PerformanceSmall.md · small-matrix performance](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/docs/PerformanceSmall.md)
- Use in training: RL policy GEMMs (batch of tens, hidden 64-256) are dominated by the packing-free path — keep separate kernels for small matrices
- Pitfalls: Kernel variants differ by row/column-major (rd/rv) storage

```
bli_blksz_init_easy( &blkszs[ BLIS_MT ],  201,  201,   -1,   -1 );
```

