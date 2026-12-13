# Adaptive Δt and parameter embedding from update size (success x1.2, failure x0.5), Newton damping growing x1.2 from 1.0 (`adaptive-step-continuation`)

- Category: `warm-start-continuation`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Adaptive Δt and parameter embedding based on update size (success x1.2, failure x0.5), Newton damping grows x1.2 from 1.0

## Cases

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- Evidence: [src/vfvm_solvercontrol.jl · Δt_grow 1.2, Δt_decrease 0.5, Δu_opt, damp_initial, damp_growth, handle_exceptions](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_solvercontrol.jl)
- Use in training: For hard steady states, embed the parameter from 0 to 1 using the previous solution as the initial value (same structure as a curriculum).
- Pitfalls: handle_exceptions=true is needed to retry with a reduced step on Newton failure.

