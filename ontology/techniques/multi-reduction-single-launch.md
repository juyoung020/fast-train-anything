# Multiple vector dots (DotProdMulti) and linear combinations in one grid=nvec kernel with one reduction buffer copy (`multi-reduction-single-launch`)

- Category: `thread-sync-reduction`
- Bottleneck: `host-sync`, `launch-overhead`
- Repositories: 1

Also known as: Multiple vector dot products (DotProdMulti) and linear combinations in one kernel with grid=nvec and a single reduction-buffer copy

## Cases

### [llnl/sundials](../../analyses/llnl__sundials.md)

- Evidence: [src/nvector/cuda/nvector_cuda.cu · N_VDotProdMulti_Cuda (grid = nvec; dotProdMultiKernel<..., GridReducerAtomic>), N_VLinearCombination_Cuda, N_VEnableFusedOps_Cuda](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/nvector/cuda/nvector_cuda.cu)
- Use in training: Where many dot products are needed (e.g. GMRES orthogonalization), finish in one kernel and one sync instead of syncing per dot product.
- Pitfalls: Setup cost of the FusedBuffer that copies pointer arrays to device — small gain with few vectors

```
grid = nvec;
InitializeReductionBuffer(x, ZERO, nvec);
dotProdMultiKernel<sunrealtype, sunindextype, GridReducerAtomic>
```

