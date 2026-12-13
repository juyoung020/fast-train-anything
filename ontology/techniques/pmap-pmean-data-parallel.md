# Split envs and batches per device, average gradients and KL with lax.pmean (`pmap-pmean-data-parallel`)

- Category: `parallelism-data`
- Bottleneck: `communication`
- Repositories: 1

Also known as: Split envs/batches per device and average gradients and KL via lax.pmean

## Cases

### [google/brax](../../analyses/google__brax.md)

- Evidence: [brax/training/gradients.py · loss_and_pgrad (jax.lax.pmean(grad, axis_name))](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/gradients.py), [brax/training/agents/ppo/train.py · kl_mean = jax.lax.pmean(kl_mean, axis_name=_PMAP_AXIS_NAME)](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/agents/ppo/train.py)
- Use in training: On multi-GPU/TPU keep envs resident per device and average only gradients
- Pitfalls: _unpmap comment "Avoid degraded performance under the new jax.pmap"; extract via addressable_shards[0]

```
value, grad = g(*args, **kwargs)
return value, jax.lax.pmean(grad, axis_name=pmap_axis_name)
```

