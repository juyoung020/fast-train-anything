# Cache model/optimizer graph traversal with nnx.cached_partial; only flatten state each step (`cached-partial-graph-traversal`)

- Category: `jit-compilation`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Cache model/optimizer graph traversal with nnx.cached_partial, only flatten state each step

## Cases

### [google/flax](../../analyses/google__flax.md)

- Evidence: [docs_nnx/guides/performance.md · nnx.cached_partial](https://github.com/google/flax/blob/485e81854669c5464699cec8fb982a67977d5e75/docs_nnx/guides/performance.md), [flax/nnx/graph.py · graph traversal](https://github.com/google/flax/blob/485e81854669c5464699cec8fb982a67977d5e75/flax/nnx/graph.py)
- Use in training: Remove framework overhead in small-model, fast-step RL training
- Pitfalls: Cached graph structure must not change during steps (Variable value updates only)

```
cached_train_step = nnx.cached_partial(train_step, model, optimizer, metrics)
```

