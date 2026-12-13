# In-place FD Jacobian + LAPACK getrf!/getrs! + backtracking Newton (`inplace-newton-fd-jacobian`)

- Category: `gradient-based`
- Bottleneck: `iteration-count`
- Repositories: 1

## Cases

### [OpenSourceAWE/VortexStepMethod.jl](../../analyses/OpenSourceAWE__VortexStepMethod.jl.md)

- Evidence: [src/solver.jl · gamma_loop! (NONLIN branch, relstep=sqrt(eps), step_fraction halved 7 times)](https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/src/solver.jl)
- Use in training: For small nonlinear systems (n up to about 100), allocation-free Newton needs far fewer iterations than relaxed fixed-point.
- Pitfalls: The Jacobian costs n_panels residual evaluations per iteration - expensive with many panels
- Pitfalls: NONLIN does not support ForwardDiff (error)

