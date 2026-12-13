# Gradient, objective, and step-size convergence + persistence (consecutive satisfied count) + stop on trajectories overlapping the same point (`layered-termination-criteria`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Gradient/objective/step-size convergence + persistence (consecutive satisfied count) + terminate trajectories overlapping the same point / Multiple termination criteria (tolfun, tolx, stagnation, condition number, divergence, timeout)

## Cases

### [CMA-ES/pycma](../../analyses/CMA-ES__pycma.md)

- Evidence: [cma/options_parameters.py · tolfun, tolfunhist, tolx, tolstagnation, tolxstagnation, tolconditioncov, tolfacupx, timeout](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/options_parameters.py), [cma/evolution_strategy.py · _CMAStopDict.__call__](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/evolution_strategy.py)
- Use in training: Avoid wasting search budget by separately detecting function-value stagnation, step-size collapse and condition-number blowup for early stop and handoff to restart.
- Pitfalls: With noise, default tolfun/tolfunhist may stop too early, so the code has a branch setting them to 0

### [idaholab/raven](../../analyses/idaholab__raven.md)

- Evidence: [ravenframework/Optimizers/GradientDescent.py · GradientDescent._requiredPersistence / _terminateFollowers](https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Optimizers/GradientDescent.py)
- Use in training: In parallel multi-start search, cut duplicate trajectories following another to save evals.
- Pitfalls: Stopping on a single satisfied check without persistence gives false convergence due to noise

