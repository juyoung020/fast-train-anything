# When a nightly A/B metric shifts over 7%, bisect between commits to find the perf regression commit (`commit-bisection-regression`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `developer-time`
- Repositories: 1

Also known as: In nightly A/B, if a metric changes by more than 7%, bisect between two commits to pinpoint the performance-regression commit

## Cases

### [pytorch/benchmark](../../analyses/pytorch__benchmark.md)

- Evidence: [bisection.py · TorchBenchBisection.run, BisectionTargetRepo.get_mid_commit](https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/bisection.py), [userbenchmark/torch-nightly/regression_detector.py · DEFAULT_REGRESSION_DELTA_THRESHOLD](https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/userbenchmark/torch-nightly/regression_detector.py)
- Use in training: When training throughput drops, automatically bisect between the last good commit and now
- Pitfalls: Dependent repos (torchvision, etc.) must be checked out at the same date (_checkout_non_target_repos)

```
DEFAULT_REGRESSION_DELTA_THRESHOLD = 0.07
delta = (treatment_metric - control_metric) / control_metric
if abs(delta) > DEFAULT_REGRESSION_DELTA_THRESHOLD: details[...] = ...
```

