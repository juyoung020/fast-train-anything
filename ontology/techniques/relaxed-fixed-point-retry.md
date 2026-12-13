# Relaxed fixed-point iteration (0.03), retry with half the relaxation on non-convergence (`relaxed-fixed-point-retry`)

- Category: `convergence-control`
- Bottleneck: `correctness-risk`, `iteration-count`
- Repositories: 1

Also known as: If the relaxed fixed-point iteration (0.03) does not converge, retry with half the relaxation factor

## Cases

### [OpenSourceAWE/VortexStepMethod.jl](../../analyses/OpenSourceAWE__VortexStepMethod.jl.md)

- Evidence: [src/solver.jl · solve_base! (relaxation_factor/2 retry), SolverSettings(max_iterations=1500, rtol=1e-5, relaxation_factor=0.03)](https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/src/solver.jl)
- Use in training: When an environment's inner nonlinear solve (trim, equilibrium) occasionally diverges, a conservative retry within a fixed budget reduces episode aborts.
- Pitfalls: On failure the iteration count can double at most

