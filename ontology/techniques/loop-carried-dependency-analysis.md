# Classify latency-bound loops by the longest path of the register/memory dependency DAG and loop-carried dependency cycle latency (`loop-carried-dependency-analysis`)

- Category: `diagnose`
- Bottleneck: `instruction-throughput`, `latency-bound`
- Repositories: 1

Also known as: Judge latency-bound from the longest path of the register/memory dependency graph (DAG) and the cross-iteration dependency-cycle latency

## Cases

### [RRZE-HPC/OSACA](../../analyses/RRZE-HPC__OSACA.md)

- Evidence: [osaca/semantics/kernel_dg.py · KernelDG.get_critical_path, KernelDG.check_for_loopcarried_dep](https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/osaca/semantics/kernel_dg.py)
- Use in training: If an accumulation or integrator loop is LCD-bound, split into several accumulators and combine at the end
- Pitfalls: Flag dependencies are ignored by default (--consider-flag-deps)
- Pitfalls: If LCD latency > port throughput, speedup requires breaking the dependency chain with unrolling and multiple accumulators

```
longest_path = nx.algorithms.dag.dag_longest_path(self.dg, weight="latency")
# LCD cycles are colored starting from the longest when exporting (export_graph)
```

