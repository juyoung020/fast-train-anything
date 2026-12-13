# Outputs as stack-allocated isbits immutable structs (`isbits-immutable-outputs`)

- Category: `memory-layout`
- Bottleneck: `memory-roundtrip`
- Repositories: 1

## Cases

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- Evidence: [lib/FlightCore/src/modeling.jl · Model (isbits warning)](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/modeling.jl), [lib/FlightPhysics/src/control.jl · PIVectorY](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightPhysics/src/control.jl)
- Use in training: Fixed-size SVector/isbits obs and reward structs copy into batch buffers without per-step heap allocation
- Pitfalls: Logging deepcopies mdl.y in SavingCallback — isbits makes it a plain value copy

```
if !isbits(y)
    @warn "The output defined for $D is not an isbits type.
    For performance reasons, it is strongly recommended to use a concrete,
    immutable, stack-allocated type as Model output"
```

