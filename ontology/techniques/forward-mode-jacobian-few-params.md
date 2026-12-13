# Exact Jacobians via jacfwd (forward mode) for residuals with few parameters and many outputs (`forward-mode-jacobian-few-params`)

- Category: `differentiation`
- Bottleneck: `numerical-drift`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Exact Jacobian via jacfwd (forward mode) for residuals with few parameters and many outputs

## Cases

### [alphabench/aeroid](../../analyses/alphabench__aeroid.md)

- Evidence: [src/aeroid/autodiff.py · jax.jit(jax.jacfwd(outputs_fn))](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/autodiff.py), [src/aeroid/estimation.py · identify(gradient='jax')](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/estimation.py)
- Use in training: When fitting a few sim parameters to data, use forward-mode AD Jacobians instead of finite differences to cut function evaluations and noise.
- Pitfalls: Differs from adaptive integrator (solve_ivp) results at ~1e-4 relative (README). Raise substeps for coarse sampling

