# Fold sample stacks into one line 'a;b;c count' as a common format across tools (`folded-stack-aggregation`)

- Category: `diagnose`
- Bottleneck: `algorithmic-complexity`, `python-overhead`
- Repositories: 1

Also known as: Fold sampled stacks into one line 'a;b;c count' and aggregate as a common cross-tool format

## Cases

### [brendangregg/FlameGraph](../../analyses/brendangregg__FlameGraph.md)

- Evidence: [stackcollapse-perf.pl · main loop (--inline, --kernel, --jit)](https://github.com/brendangregg/FlameGraph/blob/41fee1f99f9276008b7cd112fca19dc3ea84ac32/stackcollapse-perf.pl), [flamegraph.pl · flow](https://github.com/brendangregg/FlameGraph/blob/41fee1f99f9276008b7cd112fca19dc3ea84ac32/flamegraph.pl)
- Use in training: Fold training-process stacks from py-spy/perf to see the width share of Python overhead, dataloader and kernel launch
- Pitfalls: Function names are sorted alphabetically and merged, so the x-axis is not time (use --flamechart for time order)
- Pitfalls: Builds without frame pointers break stacks and produce wide [unknown] (--inline restores inlines via addr2line)

```
#  swapper;start_kernel;rest_init;cpu_idle;default_idle;native_safe_halt 1
--minwidth NUM   # omit smaller functions. In pixels or use "%"
--flamechart     # produce a flame chart (sort by time, do not merge stacks)
```

