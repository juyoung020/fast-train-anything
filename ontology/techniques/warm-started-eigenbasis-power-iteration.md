# Update via one power iteration + QR from the previous eigenbasis instead of eigh every step (SOAP) (`warm-started-eigenbasis-power-iteration`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `compute-bound`
- Repositories: 2

Also known as: Refresh from the previous eigenbasis with one power iteration + QR instead of eigh every step (SOAP) / Warm-start the QR algorithm from previous eigenvectors, skip if already good enough by off-diagonal norm

## Cases

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- Evidence: [emerging_optimizers/utils/eig.py · orthogonal_iteration](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/utils/eig.py), [emerging_optimizers/shampoo/soap_v3.py · step](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/shampoo/soap_v3.py)
- Use in training: Cuts Shampoo/SOAP preconditioner cost from O(n³) eigh to matmul+QR so it can be refreshed every step.
- Pitfalls: Seed with eigh only on the first step (init_step), then power_iter_steps=1
- Pitfalls: conjugate(diag=True) skips one full QᵀAQ matmul via (QᵀA * Qᵀ).sum(-1)

```
for _ in range(power_iter_steps):
    Q = kronecker_factor @ Q
    Q = torch.linalg.qr(Q).Q
eigvals = conjugate(kronecker_factor, Q, diag=True)   # compute only diag(QᵀAQ)
```

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- Evidence: [distributed_shampoo/preconditioner/matrix_functions.py · matrix_eigendecomposition.qr_algorithm](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/preconditioner/matrix_functions.py), [distributed_shampoo/preconditioner/matrix_functions.py · eigenvalues_estimate_criterion_below_or_equal_tolerance](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/preconditioner/matrix_functions.py)
- Use in training: On preconditioner updates, reuse nearly converged bases instead of eigendecomposing from scratch.
- Pitfalls: bool() conversion is a host sync — acceptable since checks only happen at preconditioner frequency

```
# ||B - diag(B)||_F <= tolerance * ||B||_F  (B = Qᵀ A Q)
off_diagonal_norm = torch.sqrt(norm**2 - diagonal_norm**2)
return bool(off_diagonal_norm <= tolerance * norm)
```

