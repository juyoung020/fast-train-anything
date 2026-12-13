# Select top N of 4 in registers with 6 compares and boolean majority, no integer conversion (N:M attention sparsity) (`nm-sparse-softmax-boolean-topk`)

- Category: `sparsity`
- Bottleneck: `compute-bound`
- Repositories: 1

Also known as: Select the top N of 4 within registers using 6 comparisons and boolean majority voting, with no integer conversion (N:M attention sparsity)

## Cases

### [NVIDIA/Model-Optimizer](../../analyses/NVIDIA__Model-Optimizer.md)

- Evidence: [modelopt/torch/kernels/sparsity/attention/skip_softmax_helpers.py · _sparse_nm_masks_m4](https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/kernels/sparsity/attention/skip_softmax_helpers.py)
- Use in training: A branch-free selection network usable as is in kernels needing a small-group top-k mask without sorting (sparse attention, MoE routing subgroups)
- Pitfalls: M=8 uses a tl.sort threshold method, so ties can leave more than N entries
- Pitfalls: >= comparison lets the lower index win ties - always exactly N guaranteed

```
c01 = x0 >= x1; c02 = x0 >= x2; c03 = x0 >= x3; c12 = x1 >= x2; ...
elif N == 2:  # majority: must beat at least 2 of 3
    m0 = (c01 & c02) | (c01 & c03) | (c02 & c03)
```

