# Iteration callback only counts iterations with throttled display; raise non-finite, non-converged and breakdown as exceptions at the end (`throttled-solver-callback-strict-fail`)

- Category: `postprocessing-reduction`
- Bottleneck: `correctness-risk`, `postprocessing-cost`
- Repositories: 1

Also known as: The iteration callback only counts iterations and limits display, and at the end raises non-finite, non-converged and breakdown cases as exceptions

## Cases

### [nasa/puma](../../analyses/nasa__puma.md)

- Evidence: [python/pumapy/physics_models/utils/linear_solvers.py · PropertySolver.solve / SolverDisplay](https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/python/pumapy/physics_models/utils/linear_solvers.py)
- Use in training: Inner-loop logs only count and print rarely, and failures are raised as exceptions rather than passed silently.

