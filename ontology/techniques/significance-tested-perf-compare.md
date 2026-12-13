# Judge significance of the two-sample mean difference with a z-test (95%, 1.645) in perf comparisons; gc.collect twice before running; record git sha, diff, platform (`significance-tested-perf-compare`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: In performance comparison, judge the two-sample mean difference by a z-test (95%, 1.645), gc.collect twice before running, and record git sha, diff and platform

## Cases

### [Pyomo/pyomo](../../analyses/Pyomo__pyomo.md)

- Evidence: [scripts/performance/compare.py · Result (z_threshold = 1.6448536269514722)](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/scripts/performance/compare.py), [scripts/performance/main.py · getProjectInfo / getRunInfo / pytest_runtest_call (gc.collect)](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/scripts/performance/main.py)
- Use in training: Judge training-step speed improvements by the significance of repeated samples, not a single measurement

```
#      stdev(x)**2 / card(x)  +  stdev(y)**2 / card(y) )
z_threshold = 1.6448536269514722  # 95%
```

