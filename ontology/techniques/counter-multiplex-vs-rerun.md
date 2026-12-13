# When counters are insufficient, split groups and multiplex (accepting error), or rerun reproducible work several times without multiplexing (`counter-multiplex-vs-rerun`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: When counters are short, split groups and multiplex (accepting error), or for reproducible workloads rerun multiple times without multiplexing

## Cases

### [andikleen/pmu-tools](../../analyses/andikleen__pmu-tools.md)

- Evidence: [toplev.py · execute_no_multiplex, split_groups, --no-multiplex](https://github.com/andikleen/pmu-tools/blob/2568760ffc9394ddaa7a71f0c39930e780cf2dca/toplev.py)
- Use in training: For repetitive work like training steps, run N fixed-seed steps several times to collect counters without multiplexing
- Pitfalls: Higher levels are less accurate due to multiplexing; works best for programs that repeat the same work

```
# multiplexing introduces measurement error on non-steady-state workloads
# for highly reproducible kernels --no-multiplex reruns the workload until all data is collected
```

