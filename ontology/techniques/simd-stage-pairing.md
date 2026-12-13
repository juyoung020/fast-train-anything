# Pack two independent RK stages into one SIMD vector to evaluate RHS together (`simd-stage-pairing`)

- Category: `vectorization`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Pack two independent RK stages into one SIMD vector to evaluate the RHS simultaneously

## Cases

### [SciML/OrdinaryDiffEq.jl](../../analyses/SciML__OrdinaryDiffEq.jl.md)

- Evidence: [lib/OrdinaryDiffEqSIMDRK/src/perform_step.jl · perform_step!(MER5v2ConstantCache), (f::ODEFunction)(v::AbstractArray{<:AbstractSIMD})](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqSIMDRK/src/perform_step.jl)
- Use in training: In small-state sims, use RK-stage parallelism as SIMD lanes to reduce per-entity latency
- Pitfalls: The RHS must be generalized to accept SIMD element types (ODEFunction call extended via type piracy)
- Pitfalls: Needs dedicated tables where stage dependencies are independent in pairs (MER5v2, MER6v2, RK6v4)

```
using VectorizationBase, SLEEFPirates
# c_$(x)_$(x+1) = Vec(c_$(x), c_$(x+1)); k_$(x)_$(x+1) = f(uprev + dt*(...), p, t + c*dt)
```

