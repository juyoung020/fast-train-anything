# Distributed evaluation backends (multiprocessing/joblib/dask/ray), async ones processed as they finish (`async-distributed-evaluation`)

- Category: `cpu-parallel`
- Bottleneck: `load-imbalance`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Distributed evaluation backends (multiprocessing/joblib/dask/ray); async variants process results as they finish

## Cases

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- Evidence: [src/gradient_free_optimizers/_distributed/_base.py · BaseDistribution](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_distributed/_base.py)
- Use in training: For HPO trials with uneven evaluation time (different training lengths), use async submission and completion-order processing to eliminate idle workers.
- Pitfalls: Synchronous batches wait for the slowest evaluation (tail latency)

```
Async backends enable true asynchronous
evaluation where results are processed as they arrive, keeping all
workers busy at all times.
```

