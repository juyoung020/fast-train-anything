# Stack J hyperparameter candidates and evaluate with one batched Cholesky/GLS (`batched-hyperparameter-population-eval`)

- Category: `vectorization`
- Bottleneck: `python-overhead`, `wallclock-eval-cost`
- Repositories: 1

## Cases

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- Evidence: [src/pysurrogate/dace/fit.py · batch_obj_grad](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py)
- Use in training: In HPO and PBT, evaluate several small-model candidates at once as vmap/batched tensors to remove Python-loop cost.
- Pitfalls: Memory J·n^2 - with a large sample count n the candidate count must be split (inferred)

```
The batched, lock-step counterpart of a loop over ``fit``: it builds the stacked
``(J, n, n)`` correlation tensor and runs one batched Cholesky / GLS solve, so J theta
candidates cost a single set of LAPACK calls instead of J Python-level fits.
```

