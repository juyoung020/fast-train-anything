# If the KKT matrix is independent of design variables invert once at setup; inner problem solved by one matvec (zero Newton iterations) (`constant-kkt-prefactor`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `iteration-count`
- Repositories: 1

Also known as: If the KKT matrix is independent of design variables, invert once at setup, then solve the inner problem with one matvec (zero Newton iterations)

## Cases

### [LSDOlab/lsdo_geo](../../analyses/LSDOlab__lsdo_geo.md)

- Evidence: [lsdo_geo/core/parameterization/parameterization_solver.py · ParameterizationSolver.setup_constant_kkt](https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/core/parameterization/parameterization_solver.py), [lsdo_geo/core/parameterization/parameterization_solver.py · ParameterizationSolver.solve_constant_kkt](https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/core/parameterization/parameterization_solver.py)
- Use in training: If the matrix of a repeated linear/QP solve inside the training loop is fixed, factor once outside the loop and only back-substitute per step.
- Pitfalls: Uses explicit inverse (inv/pinv); for large size or condition number less accurate and costlier than reusing an LU factorization (estimated)
- Pitfalls: User must guarantee W and A are truly constant (flag)

```
When True, the KKT matrix is inverted/factored once at setup, and every evaluation is
performed via a single direct back-substitution step (csdl.matvec) with zero Newton iterations.
self.kkt_matrix_inverse = np.linalg.inv(kkt_matrix)   # fallback np.linalg.pinv on failure
```

