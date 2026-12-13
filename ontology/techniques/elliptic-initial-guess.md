# Initial guess from an elliptic circulation distribution (`elliptic-initial-guess`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`
- Repositories: 1

## Cases

### [OpenSourceAWE/VortexStepMethod.jl](../../analyses/OpenSourceAWE__VortexStepMethod.jl.md)

- Evidence: [src/solver.jl · calculate_circulation_distribution_elliptical_wing / type_initial_gamma_distribution == ELLIPTIC](https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/src/solver.jl)
- Use in training: Start from an analytic approximation when there is no previous-step solution, and reuse the previous solution through the gamma_distribution argument when there is one.

