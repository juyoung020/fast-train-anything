# In backward skip a block matmul when its whole softmax gradient block is below filter_eps (`softmax-sparsity-grad-filter`)

- Category: `sparsity`
- Bottleneck: `compute-bound`, `tensor-core-underuse`
- Repositories: 1

Also known as: In backward, skip a block's matmul when the entire softmax-gradient block is below filter_eps

## Cases

### [apple-aiml-research/ml-cross-entropy](../../analyses/apple-aiml-research__ml-cross-entropy.md)

- Evidence: [cut_cross_entropy/cce_backward.py · _block_is_filtered / _cce_backward_kernel](https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/cce_backward.py)
- Use in training: Skip useless block ops in large-vocab softmax gradients where most probabilities are near 0
- Pitfalls: For pretraining, cce_kahan_full_c with the classifier-gradient filter disabled is recommended (slower but exact)
- Pitfalls: Filter-free cce_exact kept as the reference for correctness checks

```
d_accum = tl.exp(accum - lse[:, None])
d_accum += tl.where(is_target, -1.0, 0.0)
if (FILTER_E_GRAD and COMPUTE_DE) and (FILTER_C_GRAD and COMPUTE_DC):
    if _block_is_filtered(tl.abs(d_accum), filter_eps):
        return
```

