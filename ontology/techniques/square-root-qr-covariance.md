# Sum and condition covariances via square-root factor QR instead of direct addition (numerically stable) (`square-root-qr-covariance`)

- Category: `precision`
- Bottleneck: `ill-conditioning`, `numerical-drift`
- Repositories: 1

Also known as: Sum and conditionally invert via square-root-factor QR instead of adding covariances directly (numerically stable)

## Cases

### [pnkraemer/probdiffeq](../../analyses/pnkraemer__probdiffeq.md)

- Evidence: [probdiffeq/util/cholesky_util.py · revert_conditional / sum_of_sqrtm_factors](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/util/cholesky_util.py)
- Use in training: When a Kalman filter or uncertainty propagation must run in FP32, propagate square-root factors instead of the covariance to prevent loss of positive definiteness
- Pitfalls: Inside the module it is the right square root (A=RᵀR), elsewhere in the package the left (A=LLᵀ) - beware of mixing (module warning)

```
def revert_conditional(R_X_F, R_X, R_YX, *, solve_triu):
    # (R_Y, (R_{X|Y}, G)) = Phi(R_X, R_XF, R_{Y|X})
```

