# Reuse a solver cache built by init via reinit!(u0, p, bounds) for repeated solves and warm starts (`solver-cache-reinit`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`, `python-overhead`
- Repositories: 1

Also known as: Reuse the solver cache built by init via reinit!(u0, p, bounds) for repeated solves and warm starts

## Cases

### [SciML/Optimization.jl](../../analyses/SciML__Optimization.jl.md)

- Evidence: [lib/OptimizationBase/src/cache.jl · OptimizationCache](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/cache.jl), [docs/src/tutorials/reusage_interface.md · reinit!](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/docs/src/tutorials/reusage_interface.md)
- Use in training: In parameter sweeps and online MPC, do not rebuild the problem and AD preparation each time - reinitialize the cache and start from the previous solution.

```
cache = OptimizationBase.init(prob, Optim.BFGS())
sol = OptimizationBase.solve!(cache)
cache = OptimizationBase.reinit!(cache; p = [2.0, 50.0])
sol2 = OptimizationBase.solve!(cache)
```

