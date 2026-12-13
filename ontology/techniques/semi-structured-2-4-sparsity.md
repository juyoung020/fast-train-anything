# Choose n:m (2:4) semi-structured sparse masks per m columns by minimum OBS score w²/[H⁻¹]²_ii (`semi-structured-2-4-sparsity`)

- Category: `sparsity`
- Bottleneck: `compute-bound`, `memory-bandwidth`
- Repositories: 2

Also known as: 2:4 sparse FP8 GEMM (CUTLASS sm9x) + a sparse-compression conversion kernel, combined with per-row scales / Pick n:m (2:4) semi-structured sparse masks as the n smallest OBS scores w²/[H⁻¹]²_ii per m columns

## Cases

### [IST-DASLab/sparsegpt](../../analyses/IST-DASLab__sparsegpt.md)

- Evidence: [sparsegpt.py · SparseGPT.fasterprune (prunen/prunem)](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py)
- Use in training: For inference policy nets targeting sparse tensor core acceleration, pick 2:4 masks by OBS score
- Pitfalls: only 2:4 gets real speedup on Ampere+ sparse tensor cores; unstructured 50% gives no speed gain with this repo alone (inferred: needs dedicated kernels)

```
if prunen != 0 and i % prunem == 0:
    tmp = W1[:, i:(i + prunem)] ** 2 / (torch.diag(Hinv1)[i:(i + prunem)].reshape((1, -1))) ** 2
    mask1.scatter_(1, i + torch.topk(tmp, prunen, dim=1, largest=False)[1], True)
```

### [pytorch/ao](../../analyses/pytorch__ao.md)

- Evidence: [torchao/csrc/cuda/rowwise_scaled_linear_sparse_cutlass/rowwise_scaled_linear_sparse_cutlass.cuh · rowwise_scaled_linear_sparse_kernel_cutlass_sm9x](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/csrc/cuda/rowwise_scaled_linear_sparse_cutlass/rowwise_scaled_linear_sparse_cutlass.cuh), [torchao/csrc/cuda/to_sparse_semi_structured_cutlass_sm9x/to_sparse_semi_structured_cutlass_sm9x.cuh · to_sparse_semi_structured_cutlass_sm9x](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/csrc/cuda/to_sparse_semi_structured_cutlass_sm9x/to_sparse_semi_structured_cutlass_sm9x.cuh)
- Effect: claim: Inference 1.1x (SAM), training 1.3x (ViT); source: README.md; conditions: Blog link
- Use in training: 2:4 sparsity can be used to accelerate the forward-pass GEMM during training too (ViT 1.3x)

