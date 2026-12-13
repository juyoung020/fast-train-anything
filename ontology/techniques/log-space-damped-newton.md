# Update moles and temperature in log space with an analytic damping factor lambda from major/trace species change caps, ensuring positivity without line-search re-evaluation (`log-space-damped-newton`)

- Category: `convergence-control`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Update moles and temperature in log space and compute an analytic damping factor lambda from caps on principal-species and trace-species changes, guaranteeing positivity without line-search re-evaluation

## Cases

### [nasa/cea](../../analyses/nasa__cea.md)

- Evidence: [source/equilibrium.f90 · EqSolver_compute_damped_update_factor](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90)
- Use in training: In nonlinear equilibrium solves of concentrations, temperature and pressure with positivity constraints, prevent divergence and negative concentrations without extra residual evaluations (backtracking).
- Pitfalls: An overly conservative damping factor can increase convergence iterations in the initial region far from the solution

```
l1_denom = max(5.0d0*abs(dln_T), 5.0d0*abs(dln_n))
if (l1_denom > 2.0d0) lambda1 = 2.0d0/l1_denom
lambda = min(1.0d0, lambda1, lambda2)
```

