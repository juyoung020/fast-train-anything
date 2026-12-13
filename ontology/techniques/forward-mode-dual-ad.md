# ForwardDiff dual-number gradients (few parameters) + finite-difference fallback (`forward-mode-dual-ad`)

- Category: `differentiation`
- Bottleneck: `developer-time`
- Repositories: 2

Also known as: ForwardDiff dual-number gradients (few parameters) + finite-difference alternative / Header-only forward-mode dual-number automatic differentiation

## Cases

### [JuliaControl/ControlSystemIdentification.jl](../../analyses/JuliaControl__ControlSystemIdentification.jl.md)

- Evidence: [src/pem.jl · newpem (autodiff = AutoForwardDiff())](https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/pem.jl)
- Use in training: For identifying physics models with few parameters, forward AD is simpler and faster than reverse.
- Pitfalls: beyond a few hundred parameters, forward AD cost scales with parameter count

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- Evidence: [headeronly/tinyad.hpp · tinyad](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/headeronly/tinyad.hpp)
- Use in training: For sensitivities with respect to a few inputs (aeroelastic continuation Jacobian), dual numbers avoid finite-difference error.

