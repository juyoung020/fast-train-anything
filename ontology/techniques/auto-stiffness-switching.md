# Detect stiffness via eigenvalue estimates and auto-switch explicit/implicit solvers (consecutive-count hysteresis) (`auto-stiffness-switching`)

- Category: `integrator-solver`
- Bottleneck: `algorithmic-complexity`, `iteration-count`
- Repositories: 1

Also known as: Detect stiffness by eigenvalue estimate and automatically switch between explicit and implicit solvers (hysteresis on consecutive counts)

## Cases

### [SciML/OrdinaryDiffEq.jl](../../analyses/SciML__OrdinaryDiffEq.jl.md)

- Evidence: [lib/OrdinaryDiffEqDefault/src/default_alg.jl · is_stiff, default_autoswitch, stiffchoice, nonstiffchoice](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqDefault/src/default_alg.jl)
- Use in training: Switch to implicit integration only when the sim state enters contact or high-stiffness regions to lower average step cost
- Pitfalls: For a non-smooth RHS the eigenvalue estimate is 0/0 NaN - sent to the stiff side with a NaN-safe comparison
- Pitfalls: Switch by consecutive judgment counts to prevent oscillation (back-and-forth switching)

```
stiffness = abs(eigen_est * dt / STABILITY_SIZES[nonstiffchoice(reltol)])
bool = !(stiffness <= os * tol)   # treat NaN as stiff
# stiffchoice: len>500 -> KrylovFBDF, len>50 -> FBDF, small system/low tolerance -> Rodas5P, otherwise Rosenbrock23
```

