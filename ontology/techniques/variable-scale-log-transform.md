# Variable scaling + log transform of positive variables (`variable-scale-log-transform`)

- Category: `convergence-control`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Specify variable scales + log-transform positive variables

## Cases

### [peterdsharpe/AeroSandbox](../../analyses/peterdsharpe__AeroSandbox.md)

- Evidence: [aerosandbox/optimization/opti.py · Opti.variable (scale, log_transform -> var = np.exp(log_scale * x), bounds as var/scale)](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/optimization/opti.py)
- Use in training: Optimize and train physical parameters whose magnitudes differ by several orders (mass, area, power) in log space.
- Pitfalls: docstring - IPOPT is scale-invariant in theory, but because of floating-point precision badly scaled problems are hard to solve in practice

```
if not log_transform:
    var = scale * super().variable(n_vars)
else:
    log_scale = scale / init_guess
    log_var = log_scale * super().variable(n_vars)
    var = np.exp(log_var)
```

