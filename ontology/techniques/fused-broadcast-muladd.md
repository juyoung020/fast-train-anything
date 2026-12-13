# @muladd + @.. fused broadcast: stage updates in one loop with FMA (`fused-broadcast-muladd`)

- Category: `precision`
- Bottleneck: `memory-roundtrip`
- Repositories: 1

Also known as: @muladd + @.. fused broadcast for stage updates in one loop with FMA

## Cases

### [SciML/OrdinaryDiffEq.jl](../../analyses/SciML__OrdinaryDiffEq.jl.md)

- Evidence: [lib/OrdinaryDiffEqTsit5/src/tsit_perform_step.jl · _ode_addsteps!](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqTsit5/src/tsit_perform_step.jl)
- Use in training: Fuse state updates into one loop without temporary arrays

```
@.. broadcast = false tmp = uprev + dt * (a41 * k1 + a42 * k2 + a43 * k3)
```

