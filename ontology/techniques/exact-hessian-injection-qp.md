# For quadratic objective with linear constraints inject Lagrangian Hessian = 2W directly: one Newton step to converge without AD sweeps (`exact-hessian-injection-qp`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `iteration-count`
- Repositories: 1

Also known as: For quadratic objective with linear constraints, feed Lagrangian Hessian = 2W directly; Newton converges in 1 step without AD sweeps

## Cases

### [LSDOlab/lsdo_geo](../../analyses/LSDOlab__lsdo_geo.md)

- Evidence: [lsdo_geo/core/parameterization/parameterization_solver.py · ParameterizationSolver.__init__](https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/core/parameterization/parameterization_solver.py), [lsdo_geo/optimization/optimization.py · NewtonOptimizer](https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/optimization/optimization.py)
- Use in training: In inner optimization (e.g. MPC QP), inject known quadratic structure analytically instead of recomputing the Hessian with AD.

```
the Lagrangian Hessian with respect to alpha_s is mathematically exact 2W (since constraint
curvature nabla^2 c is zero). Setting this to True injects the constant 2W matrix directly
into the KKT matrix, completely bypassing reverse-mode autodiff sweeps ... converges in 1 Newton iteration
```

