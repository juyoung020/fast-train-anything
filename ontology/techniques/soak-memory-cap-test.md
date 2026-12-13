# In long soak runs log RSS, threads, FDs to CSV every 10 s; exit code 2 when limits are exceeded (`soak-memory-cap-test`)

- Category: `measurement`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: In long soak runs, log RSS, threads and FDs to CSV every 10 s, exit code 2 when a cap is exceeded

## Cases

### [M-BSquared/CorvusGCS](../../analyses/M-BSquared__CorvusGCS.md)

- Evidence: [src/tools/src/soak.rs · corvus-build soak --minutes 15 --csv soak.csv --max-mb 1500](https://github.com/M-BSquared/CorvusGCS/blob/cf47c0a9765796e4c0fe3f8f8395fed2eec50f08/src/tools/src/soak.rs), [.opencode/agents/perf.md · ## The soak run](https://github.com/M-BSquared/CorvusGCS/blob/cf47c0a9765796e4c0fe3f8f8395fed2eec50f08/.opencode/agents/perf.md)
- Use in training: Catch memory leaks in long RL training and replay buffers in CI with a short soak run plus a cap exit code
- Pitfalls: Must be measured with a release build (--release), not the dev profile (stated in docs)

