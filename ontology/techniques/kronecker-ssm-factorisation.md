# Factor state-space covariance as isotropic (scalar x shared matrix), blockdiag (per-dim blocks via vmap) or matfree (`kronecker-ssm-factorisation`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Factorize the state-space covariance as isotropic (scalar x shared matrix), blockdiag (per-dimension blocks via vmap) or matfree

## Cases

### [pnkraemer/probdiffeq](../../analyses/pnkraemer__probdiffeq.md)

- Evidence: [probdiffeq/_probdiffeq/ssm_impl_isotropic.py · IsotropicLatentCond](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/_probdiffeq/ssm_impl_isotropic.py), [probdiffeq/_probdiffeq/ssm_impl_blockdiag.py · BlockDiagLatentCond (func.vmap(revert_conditional))](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/_probdiffeq/ssm_impl_blockdiag.py), [probdiffeq/_probdiffeq/ssm_impl_matfree.py · state_space_model_matfree](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/_probdiffeq/ssm_impl_matfree.py)
- Use in training: Handling one nu^2 or d blocks of nu^2 instead of the (d·nu)^2 covariance of a d-dimensional state cuts the cost of high-dimensional neural ODEs and filters from O(d^3) to about O(d)
- Pitfalls: isotropic assumes the same prior for every ODE dimension (compatible only with some linearizations such as TS0)

```
revert_vmap = func.vmap(revert_conditional)
cholesky = func.vmap(cholesky_util.sum_of_sqrtm_factors)(R_stack)
```

