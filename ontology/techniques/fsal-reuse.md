# FSAL (reuse the last stage f as the next step's first stage) (`fsal-reuse`)

- Category: `algo-selection`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: FSAL (reuse the last stage's f as the next step's first stage)

## Cases

### [SciML/OrdinaryDiffEq.jl](../../analyses/SciML__OrdinaryDiffEq.jl.md)

- Evidence: [lib/OrdinaryDiffEqSIMDRK/src/perform_step.jl · initialize! (fsalfirst, fsallast)](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqSIMDRK/src/perform_step.jl)
- Use in training: Saves one RHS call per step with Tsit5/DP5-type integrators

```
integrator.fsalfirst = integrator.f(integrator.uprev, integrator.p, integrator.t) # Pre-start fsal
```

