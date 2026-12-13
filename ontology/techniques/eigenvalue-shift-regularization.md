# For rank-deficient matrices shift by the min eigenvalue then add epsilon before inverse roots (avoid epsilon absorbed by large eigenvalues) (`eigenvalue-shift-regularization`)

- Category: `precision`
- Bottleneck: `ill-conditioning`, `numerical-drift`
- Repositories: 1

Also known as: For rank-deficient matrices, shift by the minimum eigenvalue then add epsilon before the inverse root (prevents epsilon being absorbed by large eigenvalues)

## Cases

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- Evidence: [distributed_shampoo/preconditioner/matrix_functions.py · matrix_inverse_root_from_eigendecomposition](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/preconditioner/matrix_functions.py), [distributed_shampoo/preconditioner/matrix_functions.py · matrix_inverse_root_newton_schulz](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/preconditioner/matrix_functions.py)
- Use in training: Prevent NaN/Inf in second-order optimizers and covariance inverses.
- Pitfalls: Newton-Schulz inverse-root path cannot handle rank deficiency — regularize harder with relative_epsilon·‖A‖_F; tf32 cannot represent that magnitude
- Pitfalls: CUDA 11.6-12.1 eigh low-rank instability issue (README)

```
L = _matrix_perturbation(L, epsilon=-min(lambda_min, 0.0), is_eigenvalues=True)
L = _matrix_perturbation(L, epsilon=epsilon, is_eigenvalues=True)
```

