# Reuse the line search's last (value, gradient) evaluation as the next iteration state (`reuse-linesearch-evaluation`)

- Category: `training-loop`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Use the line search's last-evaluated (value, gradient) directly as the next iteration's state

## Cases

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- Evidence: [include/cppoptlib/solver/lbfgs.h · linesearch Search (State-returning overload)](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- Use in training: When objective evaluation is expensive (sim rollouts), cache the already computed value and gradient in the state to avoid re-evaluation.

```
// `next` whose `(value, gradient)` are
// captured from the line search's last internal evaluation.  No
// redundant evaluations in either direction.
```

