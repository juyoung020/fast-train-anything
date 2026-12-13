# Classify outliers as mild/severe with Tukey fences (1.5/3 IQR) and report (`tukey-outlier-classification`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `tail-latency`
- Repositories: 1

Also known as: Classify outliers as mild/severe with quartile fences (1.5 and 3 IQR) and report them

## Cases

### [bheisler/criterion.rs](../../analyses/bheisler__criterion.rs.md)

- Evidence: [src/analysis/mod.rs · tukey::classify](https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/analysis/mod.rs)
- Use in training: Do not discard the tail of the step-time distribution (GC, checkpoint saves); count it separately
- Pitfalls: Outliers are reported, not discarded (preserves tail latency info)

