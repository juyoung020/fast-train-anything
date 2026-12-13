# Judge change vs previous baseline by bootstrap t-test (p<0.05) and whether the relative-change confidence interval exceeds the noise threshold (±1%) (`bootstrap-change-detection`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Judge difference vs prior baseline by bootstrap t-test (p<0.05) and whether the relative-change CI is outside the noise threshold (+-1%)

## Cases

### [bheisler/criterion.rs](../../analyses/bheisler__criterion.rs.md)

- Evidence: [src/analysis/compare.rs · t_test, estimates (relative distributions)](https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/analysis/compare.rs), [src/lib.rs · Config defaults noise_threshold 0.01, significance_level 0.05, nresamples 100_000](https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/lib.rs)
- Use in training: For each optimization PR, count improvement/regression only when 'significant and above threshold' vs baseline
- Pitfalls: Even if statistically significant, a change within 1% is reported as 'change within noise'

```
confidence_level: 0.95, measurement_time: Duration::from_secs(5),
noise_threshold: 0.01, nresamples: 100_000, sample_size: 100,
significance_level: 0.05, warm_up_time: Duration::from_secs(3),
```

