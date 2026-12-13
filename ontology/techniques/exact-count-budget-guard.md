# Use deterministic count budgets (allocation count etc.) instead of noisy timings as regression criteria (`exact-count-budget-guard`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Use deterministic count budgets (allocation counts etc.) instead of noisy timings as regression criteria

## Cases

### [anomalyco/rune](../../analyses/anomalyco__rune.md)

- Evidence: [perf/streaming-commit.md · --check budget](https://github.com/anomalyco/rune/blob/4262ca1a28ff4dc247810d8b9ba00a9789755459/perf/streaming-commit.md)
- Effect: claim: 169 -> 118 allocations/commit, apply 0 allocations; source: perf/streaming-commit.md; conditions: streaming_commit_bench --check
- Use in training: Count kernel launches, host syncs, allocations, and recompilations in the training loop and compare exactly in CI (more deterministic than time).

```
Timing alone is not the acceptance criterion; the exact-count regression guard is.
```

