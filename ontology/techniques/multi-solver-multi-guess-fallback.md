# Sequential retries over multiple initial guesses x multiple solvers (`multi-solver-multi-guess-fallback`)

- Category: `convergence-control`
- Bottleneck: `correctness-risk`, `iteration-count`
- Repositories: 1

Also known as: Sequential retry over several initial values x several solvers

## Cases

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- Evidence: [turboflow/axial_turbine/performance_analysis.py · compute_single_operation_point](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py)
- Use in training: When sim initialization and trim occasionally fail, run alternative solvers such as hybr->lm and alternative initial values in a fixed order so the training loop does not stop
- Pitfalls: With many failed attempts wall-clock time grows a lot (failure cost is hidden)

```
solver_methods = [solver_options["method"]] + [method for method in SOLVER_MAP.keys() if method != solver_options["method"]]
for initial_guess in initial_guesses:
    ...
    for method in solver_methods:
        solver = psv.NonlinearSystemSolver(problem, **solver_options, logger = logger)
        ...
        if solver.success:
            break
```

