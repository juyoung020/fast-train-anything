# Performance metric normalized by DOFs and RHS calls (time/DOF/RHS, PID) (`dof-normalized-perf-index`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Performance index normalized by degrees of freedom and RHS call count (time/DOF/RHS, PID)

## Cases

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [docs/src/performance.md · Local RHS-only indicator / Performance index (PID)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/docs/src/performance.md), [benchmark/CUDA/run.jl · metrics["PID"] = walltime * nranks / (ndofsglobal * nrhscalls)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/benchmark/CUDA/run.jl)
- Use in training: Normalize training throughput as "core-time per entity-step" instead of env-step/s so comparison works across different scales and thread counts
- Pitfalls: One extra RHS call on the first OrdinaryDiffEq step - the first PID is discarded
- Pitfalls: Meaningless during AMR because DOF changes (only when analysis interval = AMR interval)

```
PID = t_wall * n_ranks * n_threads / (n_DOFs_global * n_calls_RHS)
```

