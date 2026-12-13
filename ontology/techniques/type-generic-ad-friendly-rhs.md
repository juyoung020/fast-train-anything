# Make integrator scratch and model executor generic over scalar type T for exact Jacobians/linearization via ForwardDiff.Dual (`type-generic-ad-friendly-rhs`)

- Category: `differentiation`
- Bottleneck: `developer-time`, `numerical-drift`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Make integrator scratch and model executor generic over scalar type T to compute exact Jacobians/linearization with ForwardDiff.Dual / Make state/parameter types generic (TF) so ForwardDiff/ReverseDiff dual numbers flow through

## Cases

### [byuflowlab/SixDOF.jl](../../analyses/byuflowlab__SixDOF.jl.md)

- Evidence: [src/SixDOF.jl · State](https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/src/SixDOF.jl), [test/testderiv.jl · wrapper](https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/test/testderiv.jl)
- Use in training: Writing the dynamics RHS type-generically yields gradients from the same code for linearization, system identification and differentiable-sim training.
- Pitfalls: Output buffers must be created with eltype(x) to hold dual numbers

```
struct State{TF}
ds = zeros(eltype(x[1]), 12)
sixdof!(ds, s0, params, time)
```

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- Evidence: [src/stepper.jl · RK4Stepper](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/stepper.jl), [src/linearize.jl · Taps](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/linearize.jl)
- Effect: claim: on sin(50x)+x^3, exact derivative error 0 vs numerical Jacobian error 4e-5; source: design/reports/20261210_pathsim_comparison/report.md; conditions: Dual scratch half + frozen discrete cells
- Use in training: Freeze discrete state and seed only continuous state/inputs as Dual to supply exact gradients for trim, LQR linearization and differentiable control learning.
- Pitfalls: Cell keys must use fully qualified type strings without module context so externally tagged Dual types match in generated functions

```
struct RK4Stepper{T} <: AbstractStepper
    x₀::Vector{T}; k₁::Vector{T}; k₂::Vector{T}; k₃::Vector{T}; k₄::Vector{T}
end
```

