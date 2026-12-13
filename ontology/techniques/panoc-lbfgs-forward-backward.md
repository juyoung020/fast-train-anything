# L-BFGS direction + line search on the forward-backward fixed-point residual over easily projected constraints (PANOC) (`panoc-lbfgs-forward-backward`)

- Category: `gradient-based`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: L-BFGS direction + line search on the forward-backward fixed-point residual over easily projectable constraints (PANOC)

## Cases

### [alphaville/optimization-engine](../../analyses/alphaville__optimization-engine.md)

- Evidence: [rust/src/core/panoc/panoc_engine.rs · lbfgs_direction / compute_fpr / gradient_step](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/core/panoc/panoc_engine.rs)
- Use in training: Projected gradient + quasi-Newton acceleration for policy-parameter/action optimization with box/ball constraints (e.g. inside sample-based MPC).
- Pitfalls: L-BFGS buffer must be reset whenever the Lipschitz constant changes (update_lipschitz_constant).

```
// fpr ← u - u_half_step
cache.lbfgs.update_hessian(&cache.gamma_fpr, u_current);
cache.direction_lbfgs.copy_from_slice(&cache.gamma_fpr);
cache.lbfgs.apply_hessian(&mut cache.direction_lbfgs);
```

