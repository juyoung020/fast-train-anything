# Replace hard cutoffs of trace species with overflow-free sigmoid gates and analytic log-limit derivatives for differentiable equilibrium (`smooth-log-concentration-gating`)

- Category: `differentiation`
- Bottleneck: `correctness-risk`, `ill-conditioning`
- Repositories: 1

Also known as: Replace hard truncation of trace species with an overflow-free sigmoid gate and analytic log-limit derivatives to support differentiable equilibrium analysis

## Cases

### [nasa/cea](../../analyses/nasa__cea.md)

- Evidence: [source/equilibrium.f90 · sigmoid_stable](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90), [source/equilibrium.f90 · compute_nj_effective](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90)
- Use in training: When coupling a thermochemical equilibrium solver to gradient-based design optimization and differentiable physics simulators, remove the non-differentiability and underflow NaNs at the trace-species truncation point.
- Pitfalls: With the default smooth_truncation=.false. the existing hard truncation is used, and if the gate width (truncation_width) is too large the trace-species contribution is distorted while too small makes the gradient steep

```
call sigmoid_stable(x, gate, gate_log)
nj_eff = exp(ln_nj) * gate
! g'/g = (1-g)/width avoids 0/0 when g underflows to zero
dln_nj_eff_dln_nj = 1.0d0 + (1.0d0 - gate)/width
```

