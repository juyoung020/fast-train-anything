# Physically bound the operating-point RPM bracket (max advance ratio → rpm_min (`physics-bounded-bracket`)

- Category: `convergence-control`
- Bottleneck: `correctness-risk`, `iteration-count`
- Repositories: 1

Also known as: Limit the operating-point RPM bracket by physics (max advance ratio -> rpm_min, KV x voltage x throttle -> rpm_max), search the lowest valid RPM if infinite, and return an infeasible result on bracket failure

## Cases

### [Setuav/PyThrust](../../analyses/Setuav__PyThrust.md)

- Evidence: [pythrust/propulsion/solver.py · PropulsionSolver.solve_operating_point / _lowest_valid_rpm](https://github.com/Setuav/PyThrust/blob/2cf072e0457d9824e4ba0797fa828ce1e2243ae0/pythrust/propulsion/solver.py)
- Use in training: Trim and equilibrium computations bracket by physical limits so brentq always converges.

