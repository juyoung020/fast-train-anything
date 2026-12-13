# Choose fsolve for square systems, otherwise SLSQP, for the mission solve (`algo-selection-optimize-vs-rootfind`)

- Category: `algo-selection`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Choose mission solver - fsolve if the system is square, otherwise SLSQP

## Cases

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- Evidence: [RCAIDE/Library/Mission/Solver/converge.py · converge](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Mission/Solver/converge.py)
- Use in training: Use root finding when residuals equal unknowns and objective minimization when there are spare degrees of freedom, matching the solver to problem structure
- Pitfalls: Default is optimize (SLSQP) + energy objective — fsolve may be cheaper for square systems (estimate)
- Pitfalls: Redirects sys.stdout to devnull during solve — not restored on exception

```
if segment.state.numerics.solver.type == "optimize":
    outputs = scipy_setup.SciPy_Solve(problem, solver=..., sense_step=..., iter=..., tolerance=...)
elif segment.state.numerics.solver.type == "root_finder":
    if number_of_unknowns != number_of_residuals: raise AttributeError(...)
    unknowns,infodict,ier,error_message = scipy.optimize.fsolve(iterate_root_finder, ...)
```

