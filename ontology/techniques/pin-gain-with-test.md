# Prove performance gains with before/after numbers and pin fixable numbers (bounds, encode counts, caps) in tests next to the code (`pin-gain-with-test`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Prove performance gains with before/after numbers and pin lockable figures (caps, encode counts, limits) with tests next to the code

## Cases

### [M-BSquared/CorvusGCS](../../analyses/M-BSquared__CorvusGCS.md)

- Evidence: [.opencode/agents/perf.md · ## How you work (Measure first / Prove it)](https://github.com/M-BSquared/CorvusGCS/blob/cf47c0a9765796e4c0fe3f8f8395fed2eec50f08/.opencode/agents/perf.md)
- Use in training: Pin hot-loop optimizations (call counts, allocation counts, sync counts) with counter tests to prevent regressions

