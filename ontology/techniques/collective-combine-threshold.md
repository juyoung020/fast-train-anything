# Tune combine threshold bytes for all-gather/reduce-scatter/all-reduce (`collective-combine-threshold`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `launch-overhead`
- Repositories: 1

## Cases

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- Evidence: [docs/gpu_performance_tips.md · --xla_gpu_all_reduce_combine_threshold_bytes etc.](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/gpu_performance_tips.md)
- Use in training: Batch collectives for many small gradient tensors to reduce call count.

