# BCL-style tolerance and penalty schedule for the augmented Lagrangian outer loop (`bcl-tolerance-schedule`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: BCL-style tolerance and penalty schedule for the augmented-Lagrangian outer loop

## Cases

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- Evidence: [include/aligator/solvers/proxddp/solver-proxddp.hxx · SolverProxDDPTpl::run (updateTolsOnSuccess, updateTolsOnFailure, setAlmPenalty)](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/solvers/proxddp/solver-proxddp.hxx)
- Use in training: In constrained policy optimization (Lagrangian RL) too, keep the inner problem loose at first and tighten only as feasibility improves to cut total iterations
- Pitfalls: A branch is needed to reset to the initial value when the penalty hits the lower bound

```
if (results_.prim_infeas <= prim_tol_) { do { updateTolsOnSuccess(); }
  while (workspace_.inner_criterion < inner_tol_); ... }
else { setAlmPenalty(mu_penal_ * bcl_params.mu_update_factor); updateTolsOnFailure();
  if (math::scalar_close(mu_penal_, bcl_params.mu_lower_bound)) setAlmPenalty(mu_init_); }
```

