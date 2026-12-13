# TSQR of a row-distributed tall matrix (local QR, log2(P)-level tree merge of R blocks), then small nxn SVD for POD (`tsqr-tree-reduction`)

- Category: `parallelism-data`
- Bottleneck: `communication`, `memory-capacity`
- Repositories: 1

Also known as: POD via TSQR of a tall row-distributed matrix (local QR -> log2(P)-stage tree merge of R blocks) followed by a small n x n SVD

## Cases

### [ArnauMiro/pyLowOrder](../../analyses/ArnauMiro__pyLowOrder.md)

- Evidence: [pyLOM/vmmath/src/qr.c · stsqr / dtsqr (nlevels = log2(next_power), MPI_Send/MPI_Recv of R)](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/vmmath/src/qr.c), [pyLOM/vmmath/src/svd.c · dtsqr_svd](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/vmmath/src/svd.c)
- Use in training: Do PCA/POD of rollout/snapshot matrices (state dim >> samples) across nodes exchanging only n x n R, bounding communication by snapshots squared
- Pitfalls: Each rank's row count must be >= column count (number of snapshots) (stated in wrapper docs)

```
// Algorithm 1 parallel QR decomposition
info = stsqr(Qi,R,Ai,m,n);
// Algorithm 2 from Sayadi and Schmid (2016) - Ui, S and VT
info = ssvd(Ur,S,VT,R,n,n);
// Compute Ui = Qi x Ur
smatmul(Ui,Qi,Ur,m,n,n);
```

