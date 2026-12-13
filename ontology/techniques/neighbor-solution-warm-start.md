# Warm-start cache and SMBO training data from previous search data (DataFrame) (`neighbor-solution-warm-start`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`, `sample-efficiency`
- Repositories: 2

Also known as: Use a neighboring subproblem's solution as the next solve's initial value / Warm-start the cache and SMBO training data from prior search data (DataFrame)

## Cases

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- Evidence: [src/gradient_free_optimizers/_memory.py · CachedObjectiveAdapter.memory(warm_start)](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_memory.py), [src/gradient_free_optimizers/optimizers/smb_opt/smbo.py · _init_warm_start_smbo](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/optimizers/smb_opt/smbo.py)
- Use in training: Feed results from a previous HPO run as initial surrogate model data for the next run.
- Pitfalls: Values outside the current search space are dropped (warning only)
- Pitfalls: nan/inf rows are filtered out

```
warm_dict = self._conv.dataframe2memory_dict(warm_start)
if warm_dict: self._storage.update(warm_dict)
```

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- Evidence: [src/algorithms/TambyVanderpooten.jl · _minimize_multiobjective! (VariablePrimalStart)](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/algorithms/TambyVanderpooten.jl)
- Use in training: For consecutive subproblems (receding-horizon MPC, parameter sweeps), pass the previous solution as the initial value.
- Pitfalls: First check with MOI.supports whether the solver supports VariablePrimalStart

```
if warm_start_supported && !isempty(solutions)
    for (x_i, start_i) in solutions[last(U_N[u][k])].x
        MOI.set(inner, MOI.VariablePrimalStart(), x_i, start_i)
```

