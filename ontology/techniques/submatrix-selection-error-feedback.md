# Orthogonalize and communicate only the top-α fraction of rows by norm, accumulate the rest via error feedback (Dion2) (`submatrix-selection-error-feedback`)

- Category: `optimizer-design`
- Bottleneck: `communication`, `compute-bound`
- Repositories: 1

Also known as: Select only the top-alpha fraction of rows by norm to orthogonalize and communicate, accumulating the rest with error feedback (Dion2)

## Cases

### [microsoft/dion](../../analyses/microsoft__dion.md)

- Evidence: [dion/dion2.py · dion2_pre_orthogonalize](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/dion2.py), [dion/dion2.py · dion2_update_megabatch_async](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/dion2.py)
- Use in training: Cuts communication and orthogonalization cost by the fraction (default 0.25). The larger the model, the smaller the quality loss (README).
- Pitfalls: The selected count k is fixed and only indices and values change - so CUDA Graph replay works
- Pitfalls: ef_decay applies only to the selected rows

```
k = max(1, int(math.ceil(fraction * num_select)))
_, indices = torch.topk(slice_norms, k_topk, dim=-1, sorted=False)
```

