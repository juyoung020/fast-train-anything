# Parameter derivatives of the converged solution in tangent mode: one linear solve per parameter, defect correction using the solver's own Newton linearization as approximate inverse (`tangent-sensitivity-defect-correction`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`, `ill-conditioning`
- Repositories: 1

Also known as: Tangent-mode derivatives of the converged solution w.r.t. parameters — one linear solve per parameter, defect correction using the solver's own Newton linearization as approximate inverse

## Cases

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- Evidence: [src/jaxrans/solvers/sensitivity.py · tangent / defect_correction](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/sensitivity.py)
- Use in training: For gradients through converging inner solvers (equilibrium/steady state), use the implicit function theorem instead of backpropagating through iterations.
- Pitfalls: With the exact Jacobian of a second-order scheme, the same line-preconditioned Krylov stalls → use defect correction x←x+G(b−Ax) (module docstring).
- Pitfalls: With many parameters, adjoint beats tangent mode (inferred).

```
_, jacobian = jax.linearize(lambda u: residual(u, p), U)
rhs = jax.jvp(lambda q: residual(U, q), (p,), (dp,))[1]
dU, errors[name] = defect_correction(jacobian, -rhs, approximate_inverse, tol, maxiter)
columns[name] = jax.jvp(outputs, (U, p), (dU, dp))[1]
```

