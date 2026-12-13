# Predict iteration count to fill min_time×1.4 from the previous run time; grow 10x when too short (`adaptive-iteration-count`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Predict iterations to fill min_time x 1.4 from the last run time, growing 10x when too short

## Cases

### [google/benchmark](../../analyses/google__benchmark.md)

- Evidence: [src/benchmark_runner.cc · BenchmarkRunner::PredictNumItersNeeded, ShouldReportIterationResults](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/src/benchmark_runner.cc)
- Use in training: Training step and kernel benches also auto-pick iteration counts to a target time instead of fixed counts
- Pitfalls: Warmup applied separately via min_warmup_time, then iterations re-predicted
- Pitfalls: Iteration cap 1e12

```
double multiplier = GetMinTimeToApply() * 1.4 / std::max(i.seconds, 1e-9);
const bool is_significant = (i.seconds / GetMinTimeToApply()) > 0.1;
multiplier = is_significant ? multiplier : 10.0;
... i.seconds >= GetMinTimeToApply() || (real_time_used >= 5 * GetMinTimeToApply())
```

