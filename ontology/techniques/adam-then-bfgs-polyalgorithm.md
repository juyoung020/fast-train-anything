# Polyalgorithm for deterministic losses: coarse Adam, then BFGS to finish (`adam-then-bfgs-polyalgorithm`)

- Category: `algo-selection`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 2

Also known as: Coarse with Adam -> finish with L-BFGS / Polyalgorithm that goes coarse with Adam then finishes with BFGS for deterministic losses

## Cases

### [SciML/Optimization.jl](../../analyses/SciML__Optimization.jl.md)

- Evidence: [lib/OptimizationPolyalgorithms/src/OptimizationPolyalgorithms.jl · PolyOpt](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationPolyalgorithms/src/OptimizationPolyalgorithms.jl)
- Use in training: In PINN, system identification and neural ODE training, switch to BFGS after 300 Adam steps to speed up final convergence.
- Pitfalls: Judge determinism by evaluating the loss twice and comparing, and maxiters is required for minibatch or stochastic losses

```
deterministic = first(loss(θ)) == first(loss(θ))
res1 = OptimizationBase.solve(prob, Optimisers.Adam(0.01), args...; maxiters = 300)
optprob2 = remake(prob, u0 = res1.u)
res1 = OptimizationBase.solve(optprob2, Optim.BFGS(initial_stepnorm = 0.01), ...)
```

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- Evidence: [deepxde/model.py · compile(lr ... For L-BFGS ...)](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/model.py), [deepxde/optimizers/tensorflow/tfp_optimizer.py · lbfgs_minimize](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/optimizers/tensorflow/tfp_optimizer.py)
- Use in training: For deterministic losses (system identification, surrogate fitting), accelerate convergence with quasi-Newton after first-order optimization.
- Pitfalls: L-BFGS assumes full batch (fixed collocation) — weak to minibatch noise

