# RMSNorm stores only a per-row inverse std scalar and recomputes normalized values in backward (`save-rstd-recompute-norm`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`, `memory-bandwidth`
- Repositories: 1

Also known as: RMSNorm stores only the per-row inverse standard deviation scalar and recomputes the normalized values in backward

## Cases

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- Evidence: [unsloth/kernels/rms_layernorm.py · _rms_layernorm_forward](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/rms_layernorm.py), [unsloth/kernels/rms_layernorm.py · _rms_layernorm_backward (TRAIN_W partial sums)](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/rms_layernorm.py)
- Use in training: Cut normalization-layer activation memory from a hidden array to 1 float per row
- Pitfalls: dW uses per-program fp32 partial sums added up later (avoiding atomic-operation contention)

```
row_var = tl.sum(X_row * X_row, axis = 0) / n_cols
inv_var = tl.math.rsqrt(row_var + eps_f32)
tl.store(r, inv_var)
normed = X_row * inv_var
```

