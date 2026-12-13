# Timing wrapper returns the original function unless env var QUARTO_REPORT_PERFORMANCE_METRICS is set (`zero-cost-opt-in-timing-wrapper`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `python-overhead`
- Repositories: 1

Also known as: The function-instrumentation wrapper returns the original function as is if the environment variable (QUARTO_REPORT_PERFORMANCE_METRICS) is absent - zero overhead when instrumentation is off, per-function Stats accumulate when on

## Cases

### [quarto-dev/quarto-cli](../../analyses/quarto-dev__quarto-cli.md)

- Evidence: [src/core/performance/function-times.ts · makeTimedFunction / makeTimedFunctionAsync / functionTimes](https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/core/performance/function-times.ts), [src/project/target-index-cache-metrics.ts · inputTargetIndexCacheMetrics (hits / misses / invalidations)](https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/project/target-index-cache-metrics.ts)
- Use in training: Make training-loop instrumentation hooks return the original function when off so measurement code does not cut default-path speed
- Pitfalls: Whether to wrap is decided by the environment variable at module load (cannot be toggled while running)

```
if (env.get("QUARTO_REPORT_PERFORMANCE_METRICS") === undefined) {
  return fn;
}
```

