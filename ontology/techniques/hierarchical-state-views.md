# Submodels share views into the parent flat state vector (`hierarchical-state-views`)

- Category: `memory-layout`
- Bottleneck: `memory-roundtrip`, `python-overhead`
- Repositories: 1

Also known as: Submodels share views of the parent's flat state vector

## Cases

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- Evidence: [lib/FlightCore/src/modeling.jl · Model (constructor)](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/modeling.jl), [lib/FlightCore/src/sim.jl · f_ode_wrapper!](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/sim.jl)
- Use in training: Keep composite env state (airframe+engine+gear+controller) in one contiguous buffer with submodules as views, linking to the integrator with a single copy
- Pitfalls: Model u/x/ẋ/s fields are const — reassigning breaks hierarchy references (noted in comments)

```
child_properties = map((y, u, ẋ, x, s), (Y, U, Ẋ, X, S)) do parent_property, T
    if child_name in propertynames(parent_property)
        getproperty(parent_property, child_name)   # ComponentArray view
...
has_x(mdl) && (mdl.x .= u)   # integrator state -> model, one broadcast copy
f_ode!(mdl)
has_x(mdl) && (u̇ .= mdl.ẋ)
```

