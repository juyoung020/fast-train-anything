# Share identical in-flight requests + bounded LRU cache versioned by input metadata + concurrency cap (`versioned-shared-job-cache`)

- Category: `data-pipeline`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

## Cases

### [K-Dense-AI/k-dense-byok](../../analyses/K-Dense-AI__k-dense-byok.md)

- Evidence: [docs/performance.md · Scientific previews](https://github.com/K-Dense-AI/k-dense-byok/blob/6a55f5ce6f4bd9ac7ff75d01ec20d7f27073a9f0/docs/performance.md)
- Use in training: inferred: in an eval/render job server, merge evaluation requests for the same checkpoint and cache results by input hash
- Pitfalls: results whose input changed mid-processing are not cached (avoids races)

```
one process-wide queue runs at most two preview jobs. Identical requests share work.
Success-only LRU caching is bounded to 64 entries / 16 MiB / five minutes.
changed inputs during processing are not cached.
```

