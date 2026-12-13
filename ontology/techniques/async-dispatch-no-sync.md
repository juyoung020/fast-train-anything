# Split the batch into num_substeps and enqueue the next forward_backward before awaiting the previous result to keep the remote GPU pipeline full (`async-dispatch-no-sync`)

- Category: `launch-sync`
- Bottleneck: `gpu-idle`, `host-sync`, `latency-bound`, `measurement-error`, `python-overhead`
- Repositories: 3

Also known as: Absorb Python overhead via async dispatch: with large models/batches jax.jit and nnx.jit times converge / Hide Python overhead with async dispatch; measure with block_until_ready / Split the batch into num_substeps and enqueue the next forward_backward before waiting for the previous result to keep the remote GPU pipeline full

## Cases

### [google/flax](../../analyses/google__flax.md)

- Evidence: [docs_nnx/guides/performance.md · Asynchronous dispatch](https://github.com/google/flax/blob/485e81854669c5464699cec8fb982a67977d5e75/docs_nnx/guides/performance.md)
- Use in training: No value reads (.item, print) inside the step

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- Evidence: [docs/async_dispatch.rst · jax.Array future, block_until_ready](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/async_dispatch.rst)
- Use in training: Pull logging values only every few steps in the training loop; benchmarks end with block_until_ready.
- Pitfalls: print of results, float(), np.asarray force a sync — using them in the loop breaks the pipeline
- Pitfalls: Timing without block_until_ready measures only dispatch time

### [thinking-machines-lab/tinker-cookbook](../../analyses/thinking-machines-lab__tinker-cookbook.md)

- Evidence: [tinker_cookbook/rl/train.py · train_step](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/rl/train.py)
- Use in training: When using a remote asynchronous training API, enqueue requests ahead.

```
Pipelines ``forward_backward`` and ``optim_step`` so they land on the same
clock cycle, maximizing GPU utilization.
```

