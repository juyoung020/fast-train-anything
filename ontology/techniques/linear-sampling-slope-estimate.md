# Grow repetitions per sample as d,2d,..,nd and estimate per-call cost from the time-vs-repetitions slope (removes constant overhead) (`linear-sampling-slope-estimate`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Increase iterations per sample as d,2d,..,nd and estimate per-iteration cost from the time-vs-iterations slope (removes constant overhead)

## Cases

### [bheisler/criterion.rs](../../analyses/bheisler__criterion.rs.md)

- Evidence: [src/lib.rs · ActualSamplingMode::iteration_counts](https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/lib.rs), [src/analysis/mod.rs · regression (Slope::fit bootstrap)](https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/analysis/mod.rs)
- Use in training: Measure training-step benches at several iteration counts to split slope=per-step cost and intercept=fixed cost (sync, launch)
- Pitfalls: If one iteration is so long that d=1, warns about exceeding target time -> Flat sampling recommended
- Pitfalls: Iteration counts are planned from the warmup mean (met), so a short warmup gives a wrong plan

```
// Solve: [d + 2*d + 3*d + ... + n*d] * met = m_ns
let total_runs = n * (n + 1) / 2;
let d = ((m_ns as f64 / met / total_runs as f64).ceil() as u64).max(1);
data.bootstrap(config.nresamples, |d| (Slope::fit(&d).0,))
```

