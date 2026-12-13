# Separate fully unrolled BCSR factorization and multiply kernels per block size (1-6, 8) (`block-size-specialized-kernels`)

- Category: `registers-occupancy`
- Bottleneck: `instruction-throughput`, `memory-bandwidth`
- Repositories: 1

Also known as: Separate fully unrolled BCSR factorization and product kernels for each block size (1-6, 8)

## Cases

### [smdogroup/tacs](../../analyses/smdogroup__tacs.md)

- Evidence: [src/bpmat/BCSRMatFact3.cpp · BCSRMatFactor3](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/bpmat/BCSRMatFact3.cpp), [src/bpmat/BCSRMatMult3.cpp · (block-3 product)](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/bpmat/BCSRMatMult3.cpp)
- Use in training: Keep small fixed-size per-entity matrices (3x3 rotation, 6x6 inertia) register-resident with size-specific unrolled kernels
- Pitfalls: One file per block size -> code duplication, and every version must be updated on a change

```
TacsScalar *a = &A[9 * j];
TacsScalar *b = &A[9 * diag[cj]];
d00 = a[0] * b[0] + a[1] * b[3] + a[2] * b[6];
d10 = a[3] * b[0] + a[4] * b[3] + a[5] * b[6];
```

