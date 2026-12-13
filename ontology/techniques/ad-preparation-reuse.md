# DifferentiationInterface prepare_*: build AD preparation and work buffers once, then reuse (`ad-preparation-reuse`)

- Category: `memory-layout`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`, `python-overhead`
- Repositories: 2

Also known as: Build AD preparation (prepare_gradient/jacobian/hessian) once and reuse it for all evaluations / Create AD preparation and work buffers once via DifferentiationInterface prepare_* and reuse

## Cases

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- Evidence: [src/controller/nonlinmpc.jl · prepare_gradient / prepare_jacobian / Cache(...)](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/controller/nonlinmpc.jl)
- Use in training: When differentiating a same-size problem every control cycle, build tapes, coloring and buffers once at construction.
- Pitfalls: Cache args are managed by DI so they work with dual-number types - using your own global buffers gives AD type mismatches

```
J_cache = (Cache(ΔŨ), Cache(x̂0end), Cache(Ue), Cache(Ŷe), ...)
∇J_prep = prepare_gradient(J!, mpc.gradient, mpc.Z̃, J_cache...)
```

### [SciML/Optimization.jl](../../analyses/SciML__Optimization.jl.md)

- Evidence: [lib/OptimizationBase/src/OptimizationDIExt.jl · instantiate_function](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/OptimizationDIExt.jl), [lib/OptimizationBase/src/OptimizationDISparseExt.jl · _instantiate_function](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/OptimizationDISparseExt.jl)
- Use in training: Prepare the differentiation function's tape, work buffers and coloring results once outside the training loop and reuse every step.
- Pitfalls: Preparation is bound to the input type: if _prep_valid(Tx0, θ) is false (type changed), it falls to a slow path without preparation
- Pitfalls: If the user supplies f.grad, no separate AD fg! is built (reason stated in a comment)

```
prep_grad = prepare_gradient(f.f, adtype.dense_ad, x, Constant(p))
function grad(res, θ)
    return gradient!(f.f, res, prep_grad, adtype.dense_ad, θ, Constant(p))
end
```

