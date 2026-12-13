# FDDP: start with multiple-shooting gaps open and shrink gaps and cost together via line search (+ thread-count-based hybrid shooting segments) (`feasibility-driven-multiple-shooting`)

- Category: `warm-start-continuation`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: FDDP that starts with multiple-shooting gaps open and reduces gaps and cost together via line search (+ hybrid shooting segments based on thread count)

## Cases

### [loco-3d/crocoddyl](../../analyses/loco-3d__crocoddyl.md)

- Evidence: [include/crocoddyl/core/solvers/fddp.hxx · SolverFDDPTpl ctor (HybridShoot Tshoot = T / max(3, nthreads)), tryStep, dPhiexp_](https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/solvers/fddp.hxx)
- Use in training: When generating RL demonstrations/initialization data via trajectory optimization, converges even from infeasible initial guesses (interpolated trajectories).
- Pitfalls: Single shooting (SingleShoot) ignores the dynamics feasibility term.

```
const std::size_t Tshoot = std::max(std::size_t(1),
    problem_->get_T() / std::max((std::size_t)3, problem_->get_nthreads()));
dPhiexp_ = dVexp_ + steplength_ * upsilon_ * dfeas_;
```

