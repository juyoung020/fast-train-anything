# Speculative parallel evaluation of candidate points + cancel unneeded ones + value cache (`speculative-parallel-eval-cancel`)

- Category: `gradient-free`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Speculative parallel evaluation of candidate points + cancel the unneeded + value cache

## Cases

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- Evidence: [core/src/main/java/info/openrocket/core/optimization/general/ParallelExecutorCache.java · compute / waitFor / abort](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/optimization/general/ParallelExecutorCache.java), [core/src/main/java/info/openrocket/core/optimization/general/multidim/MultidirectionalSearchOptimizer.java · optimize](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/optimization/general/multidim/MultidirectionalSearchOptimizer.java)
- Use in training: In expensive sim-based hyperparameter and design search, evaluating next-step candidates in parallel in advance and cancelling the rest after the decision reduces wall clock.
- Pitfalls: useExpansion and useCoordinateSearch are final false, so in practice only the reflection step is parallel
- Pitfalls: Cancelled points are also stored in the cache if already finished - not discarded

```
functionExecutor.compute(reflection);
if (useCoordinateSearch) functionExecutor.compute(coordinateSearch);
if (useExpansion) functionExecutor.compute(expansion);
functionExecutor.waitFor(reflection);
if (accept(reflection, currentValue)) functionExecutor.abort(coordinateSearch);
```

