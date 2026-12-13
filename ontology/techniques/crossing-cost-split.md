# bench reports per-function original ns and port-only (port_ns) (`crossing-cost-split`)

- Category: `measurement`
- Bottleneck: `launch-overhead`, `measurement-error`
- Repositories: 1

Also known as: bench splits per-function original ns, port alone (port_ns) and boundary crossing (crossing_ns) to distinguish 'slow port vs costly crossing' and gives a verdict (ship/keep/speed up/port bigger)

## Cases

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- Evidence: [src/bench.rs · per_call / measure / explain_lines](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/bench.rs), [src/harness.rs · BenchRow.port_ns / crossing_ns](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/harness.rs)
- Use in training: Measure kernel time separately from host↔device sync and launch cost to decide between 'make the kernel faster' and 'batch larger'
- Pitfalls: Repeats for min_ms (default 200ms) to get per-call time
- Pitfalls: Warns if the machine is busy by load average, or if Node version differs from engines

```
let with = per_call(cases, min, &call);
let without = per_call(cases, min, &copy);
... "ns": (with - without).max(0.0)
```

