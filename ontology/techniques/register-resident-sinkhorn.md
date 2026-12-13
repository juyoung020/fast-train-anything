# Run mHC mixing-matrix Sinkhorn normalization on token-block fragments (registers) so row/column sum iterations stay in registers (`register-resident-sinkhorn`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-roundtrip`
- Repositories: 1

Also known as: Load mHC mixing-matrix Sinkhorn normalization into token-block fragments (registers) and run all row/column-sum iterations in registers

## Cases

### [deepseek-ai/TileKernels](../../analyses/deepseek-ai__TileKernels.md)

- Evidence: [tile_kernels/mhc/sinkhorn_cuda.py · mhc_sinkhorn_fwd_cuda](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/sinkhorn_cuda.py)
- Use in training: For iterative normalization of small matrices, iterate in registers instead of launching a kernel per iteration.

```
for _ in T.serial(repeat - 1):
    T.reduce_sum(comb_frag, row_sum, dim=2)
    ... comb_frag[i, j, k] / (row_sum[i, j] + eps)
    T.reduce_sum(comb_frag, col_sum, dim=1)
```

