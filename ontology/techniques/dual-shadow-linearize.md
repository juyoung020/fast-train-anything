# Cache ForwardDiff dual-number shadow objects for Jacobians (linearization) (`dual-shadow-linearize`)

- Category: `differentiation`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: Cache ForwardDiff dual-number element-type shadow objects for the Jacobian (linearization)

## Cases

### [OpenSourceAWE/VortexStepMethod.jl](../../analyses/OpenSourceAWE__VortexStepMethod.jl.md)

- Evidence: [src/solver.jl · linearize / make_dual_shadow (shadow_ref cache, DifferentiationInterface backend)](https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/src/solver.jl)
- Use in training: Provide the aerodynamic Jacobian with respect to control inputs for model-based control and system identification.
- Pitfalls: Differentiates the entire fixed-point iteration (unrolled) - not implicit differentiation

