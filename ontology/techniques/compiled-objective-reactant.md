# Trace-compile objective and derivatives with Reactant (XLA) and cache thunks per signature (`compiled-objective-reactant`)

- Category: `jit-compilation`
- Bottleneck: `launch-overhead`, `pcie-transfer`, `python-overhead`
- Repositories: 1

Also known as: Trace-compile the objective and derivatives with Reactant (XLA) and cache thunks per signature

## Cases

### [SciML/Optimization.jl](../../analyses/SciML__Optimization.jl.md)

- Evidence: [lib/OptimizationReactant/src/OptimizationReactant.jl · CompiledCall](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationReactant/src/OptimizationReactant.jl)
- Use in training: Compile loss + gradient as one program on the same principle as jax.jit, with data resident on the device.
- Pitfalls: Passing a host Array causes a host-to-device copy on every call, so put u0/p on the device in advance with to_rarray
- Pitfalls: Track AbstractFloat (track_numbers) so scalar parameters are not baked in as constants
- Pitfalls: Second derivatives are assembled densely with width-1 forward-over-reverse HVP

```
thunk = get!(c.thunks, map(typeof, rargs)) do
    return GPUArraysCore.allowscalar(() -> Reactant.compile(c.f, rargs))
end
```

