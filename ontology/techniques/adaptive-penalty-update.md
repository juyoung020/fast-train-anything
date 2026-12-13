# Adapt ADMM penalty rho via spectral (max/min eigenvalue)/OSQP/linear rules (`adaptive-penalty-update`)

- Category: `gradient-based`
- Bottleneck: `correctness-risk`, `ill-conditioning`, `iteration-count`
- Repositories: 2

Also known as: Adaptively update the ADMM penalty rho by spectral (max/min eigenvalue), OSQP or linear rules / Make constraints differentiable terms with penalty and log/inverse (relaxed barrier) losses

## Cases

### [pnnl/neuromancer](../../analyses/pnnl__neuromancer.md)

- Evidence: [src/neuromancer/loss.py · PenaltyLoss / BarrierLoss](https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/loss.py)
- Use in training: Put constraint violations in as a loss in learning-based optimization and safe RL.
- Pitfalls: A barrier is undefined in the infeasible region - relax with upper_bound and shift

```
self.barriers = {'log10': lambda value: -torch.log10(-value), ...}
```

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- Evidence: [include/pinocchio/src/algorithm/solvers/admm-solver.hxx · ADMMSpectralUpdateRule / ADMMOSQPUpdateRule / ADMMLinearUpdateRule](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/solvers/admm-solver.hxx)
- Use in training: Automatically tuning the penalty and step size of in-step iterative solves to the problem's condition number converges in fewer iterations than a fixed setting
- Pitfalls: Changing rho requires refactorization (updateDamping), so the update frequency is limited by rho_min_update_frequency

```
admm_update_rule_container.spectral_rule = ADMMSpectralUpdateRule(
  settings.ratio_primal_dual, ..., settings.spectral_rho_power_factor);
ws.delassus_largest_eigenvalue = computeDelassusLargestEigenvalue(G, ws);  // Lanczos
```

