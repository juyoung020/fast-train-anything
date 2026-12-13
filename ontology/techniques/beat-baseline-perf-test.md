# Performance regression test passes only if it beats the wrapped baseline algorithm by a margin (`beat-baseline-perf-test`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `measurement-error`
- Repositories: 1

Also known as: Performance regression test = must be better than the wrapped baseline algorithm by a large margin to pass

## Cases

### [the-dual-space/pysamoo](../../analyses/the-dual-space__pysamoo.md)

- Evidence: [tests/test_performance.py · module docstring](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/tests/test_performance.py)
- Use in training: Pin training-speedup changes in CI as a 'win rate/score beats baseline by a large margin' inequality, and track only drift with loose goldens for exact numbers.
- Pitfalls: slow mark - leave out of the gate that runs on every edit and run only in the full pre-release tests

```
* Assertions on a large-margin inequality (SAO score < half the baseline's). An inequality with
  a wide margin is robust across platforms/BLAS, unlike a committed float value.
* Golden snapshots of the exact seed-1 scores for drift tracking (loose tolerance)
```

