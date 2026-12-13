# Aggregate mean, median, stddev, and coefficient of variation over repetitions, with an option to report aggregates only (`repetition-aggregate-stats`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Aggregate mean, median, stddev and coefficient of variation over repetitions, option to report aggregates only

## Cases

### [google/benchmark](../../analyses/google__benchmark.md)

- Evidence: [src/statistics.cc · StatisticsMean, StatisticsMedian, StatisticsStdDev, StatisticsCV](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/src/statistics.cc)
- Use in training: Compare training throughput with median plus CV; withhold conclusions if CV is large

