# Linear/quadratic penalties smoothly activating inequality constraints via mellowmax (`smooth-penalty-mellowmax`)

- Category: `gradient-based`
- Bottleneck: `ill-conditioning`
- Repositories: 1

Also known as: Linear and quadratic penalties smoothly activating inequality constraints via mellowmax

## Cases

### [LSDOlab/lsdo_geo](../../analyses/LSDOlab__lsdo_geo.md)

- Evidence: [lsdo_geo/core/parameterization/parameterization_solver.py · ParameterizationSolver.add_inequality_constraint](https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/core/parameterization/parameterization_solver.py)
- Use in training: Use a smooth approximation instead of ReLU for constraint penalties in training losses, compatible with second-order methods.
- Pitfalls: Large activation coefficient approaches ReLU and hurts Newton convergence (estimated)

