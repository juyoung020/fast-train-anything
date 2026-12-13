# NNCG: Newton direction via CG preconditioned by a randomized Nyström Hessian approximation + Armijo line search (`nystrom-pcg-newton`)

- Category: `gradient-based`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: NNCG — Newton direction via CG preconditioned with a randomized Nyström-approximated Hessian + Armijo line search

## Cases

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- Evidence: [deepxde/optimizers/pytorch/nncg.py · _nystrom_pcg / _apply_nys_precond_inv / _armijo](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/optimizers/pytorch/nncg.py)
- Use in training: When the loss landscape is ill-conditioned as in PINNs, low-rank Nyström preconditioning makes second-order methods affordable.
- Pitfalls: Requires repeated Hessian-vector products (torch.func.vmap) — memory burden for nets with many params

```
def _apply_nys_precond_inv(U, S_mu_inv, mu, lambd_r, x):
    z = U.T @ x
    z = (lambd_r + mu) * (U @ (S_mu_inv * z)) + (x - U @ z)
```

