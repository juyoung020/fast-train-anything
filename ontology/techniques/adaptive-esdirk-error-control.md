# Adaptive stepping with embedded error estimates ESDIRK/RK (DP54, BS32, ESDIRK43 etc.) + rollback on rejection (`adaptive-esdirk-error-control`)

- Category: `integrator-solver`
- Bottleneck: `iteration-count`, `numerical-drift`
- Repositories: 1

Also known as: Adaptive steps with built-in error-estimating ESDIRK/RK (DP54, BS32, ESDIRK43, etc.) + rollback on rejection

## Cases

### [pathsim/pathsim](../../analyses/pathsim__pathsim.md)

- Evidence: [src/pathsim/solvers/_rungekutta.py · ExplicitRungeKutta](https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/solvers/_rungekutta.py), [src/pathsim/solvers/esdirk43.py · ESDIRK43](https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/solvers/esdirk43.py)
- Use in training: Use ESDIRK adaptive steps for offline data generation with stiff subsystems and fixed steps for training-loop environments.
- Pitfalls: Adaptive steps conflict with batch and GPU parallelism (dt differs per entity) - fixed steps are usually better for training environments

