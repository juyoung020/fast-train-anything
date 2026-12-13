# Reshape batch to (AccumStep, Microbatch) and accumulate with jax.lax.scan (fold) (`scan-microbatch-accumulation`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`, `memory-capacity`, `recompilation`
- Repositories: 3

Also known as: Reshape the batch to (AccumStep, Microbatch) and accumulate with jax.lax.scan (fold) - the microbatch loop becomes one compiled graph, with accumulation dtype and sharding specified / Split batch into num_microbatches for gradient accumulation (fori_loop) / microbatch reshapes the batch axis into (n, m) and computes sequentially via fori_loop, combining sum/mean/running_mean/concat accumulators

## Cases

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- Evidence: [optax/microbatching/_microbatching.py · microbatch](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/microbatching/_microbatching.py), [optax/microbatching/_microbatching.py · reshape_batch_axis](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/microbatching/_microbatching.py)
- Use in training: Split large PPO minibatches to fit in memory.
- Pitfalls: taking grad inside fori_loop makes JAX store/recompute all iteration residuals; microbatch the grad from outside
- Pitfalls: running_mean is numerically stable, mean divides by n

### [google-research/t5x](../../analyses/google-research__t5x.md)

- Evidence: [t5x/trainer.py · accumulate_grads_microbatched](https://github.com/google-research/t5x/blob/2045b332cf19887885a74ef1bd6b2adb2a7ca634/t5x/trainer.py)
- Use in training: Large global batches within memory limits

### [marin-community/levanter](../../analyses/marin-community__levanter.md)

- Evidence: [src/levanter/grad_accum.py · microbatched / _reshape_for_microbatch](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/grad_accum.py)
- Use in training: Fit large batches in memory in JAX - one compile with scan instead of a Python loop.
- Pitfalls: The batch must be an integer multiple of the microbatch.
- Pitfalls: Split the PRNG key per microbatch.

```
Microbatch = Batch.resize(microbatch_size)
AccumStep = Axis("accum_step", num_micro_steps)
acc = zeros_like_tree(r_shape, accum_axis_mapping, accum_dtype)
args = _reshape_for_microbatch(Batch, Microbatch, AccumStep, args, compute_axis_mapping)
```

