# For components linear in inputs, declare Jacobian (XᵀX)⁻¹Xᵀ once as constant val at setup; skip compute_partials (`constant-linear-jacobian-declare`)

- Category: `differentiation`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: For components whose output is linear in the input, declare the Jacobian (XᵀX)⁻¹Xᵀ once as a constant val at setup and skip compute_partials

## Cases

### [nasa/UQPCE](../../analyses/nasa__UQPCE.md)

- Evidence: [uqpce/mdao/coeffcomp.py · CoefficientsComp.setup (declare_partials val=...)](https://github.com/nasa/UQPCE/blob/33b6435578e7f2fc4e2cc49c186ccf19a3a9616d/uqpce/mdao/coeffcomp.py)
- Use in training: Precompute derivatives of linear post-processing (normalization, mean, statistics) as constants to remove per-iteration recomputation
- Pitfalls: Uses an explicit inv (reusing a factorization is numerically safer)

```
self.declare_partials(of='matrix_coeffs', wrt='responses',
    val=np.dot(np.linalg.inv(self._basis_transform), self._var_basis_T))
```

