# Anderson-accelerated fixed-point iteration only on connections closing algebraic loops (ConnectionBooster) (`anderson-acceleration`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`
- Repositories: 2

Also known as: Anderson acceleration on fixed-point iteration (ADMM) + a safeguard that resets history on deterioration / Anderson-accelerated fixed-point iteration only on the algebraic-loop-closing connection (ConnectionBooster)

## Cases

### [pathsim/pathsim](../../analyses/pathsim__pathsim.md)

- Evidence: [src/pathsim/optim/booster.py · ConnectionBooster](https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/optim/booster.py), [src/pathsim/optim/anderson.py · Anderson.step](https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/optim/anderson.py)
- Use in training: Attach Anderson acceleration to implicit integration, algebraic loops and inner fixed-point iterations (e.g., trim) to cut iteration counts.
- Pitfalls: restart option when history m is reached, and _singular_step handling when singular
- Pitfalls: Jacobian information can be combined via the NewtonAnderson variant

```
self.accelerator = Anderson(tolerance_abs=tolerance_fpi, tolerance_rel=tolerance_fpi_rel)
...
C, *_ = np.linalg.lstsq(dR.T, _res, rcond=None)
```

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- Evidence: [include/pinocchio/src/algorithm/solvers/admm-solver.hxx · ADMMConstraintSolverTpl::solve (anderson_history)](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/solvers/admm-solver.hxx), [include/pinocchio/src/algorithm/solvers/anderson-acceleration.hxx · AndersonAcceleration](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/solvers/anderson-acceleration.hxx)
- Use in training: When an iterative fixed-point problem sits inside a step, such as contact solving or implicit integration, Anderson acceleration cuts iteration count and step time
- Pitfalls: If accelerated iteration worsens primal feasibility, revert to the pre-acceleration iterate and clear the history

```
ws.anderson_history.fit();
ws.anderson_history.getAcceleratedIterates(ws.x_anderson, ws.z_anderson);
if (anderson_primal_feasibility >= anderson_previous_primal_feasibility
    && ws.anderson_history.size() == ws.anderson_history.capacity())
  { ... ws.anderson_history.clear(); }
```

