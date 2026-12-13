# jax.checkpoint policy selects save / recompute / CPU offload (`remat-policy`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`
- Repositories: 1

Also known as: Choose save/recompute/CPU offload via jax.checkpoint policies

## Cases

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- Evidence: [jax/_src/ad_checkpoint.py · checkpoint_policies (dots_with_no_batch_dims_saveable, save_only_these_names, offload_dot_with_no_batch_dims)](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/ad_checkpoint.py), [docs/gradient-checkpointing.md · Custom policies for offload](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/gradient-checkpointing.md)
- Use in training: Control activation memory of long BPTT/differentiable sim rollouts with a one-line policy to grow the batch.
- Pitfalls: Recomputation adds FLOPs — the default recommendation is to save FLOP-bound matmul results and recompute cheap elementwise ops

