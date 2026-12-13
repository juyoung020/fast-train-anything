# Equilibrate numeric coordinates by Jacobian column norms (monotonically decreasing factors) (`jacobian-column-equilibration`)

- Category: `convergence-control`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Equilibrate numerical coordinates by Jacobian column norms (monotonically decreasing coefficients)

## Cases

### [turbo-sim/pysolver_view](../../analyses/turbo-sim__pysolver_view.md)

- Evidence: [src/pysolver_view/roots/solvers/scaling.py · JacobianScaling.update](https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/src/pysolver_view/roots/solvers/scaling.py)
- Use in training: Cuts iteration counts of inner Newton/LM solves (trim, implicit integration) that solve variables with very different physical units (temperature K, pressure Pa) together.
- Pitfalls: Compute column norms in log space (prevents overflow/underflow), coefficients clamped to [sqrt(eps), 1/sqrt(eps)]
- Pitfalls: The reference is the median of the first Jacobian's column norms, and afterwards only the maximum is updated so coefficients do not grow again (prevents oscillation)

```
self._largest_log_norm = np.maximum(self._largest_log_norm, log_norms)
self.factors[known] = np.exp(np.clip(
    self._reference_log_norm - self._largest_log_norm[known],
    -log_limit, log_limit))
```

