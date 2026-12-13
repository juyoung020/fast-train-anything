# Solve all equations simultaneously instead of nested iteration (`equation-oriented-simultaneous-solve`)

- Category: `problem-structure`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Solve the whole set of equations simultaneously instead of nested iterations

## Cases

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- Evidence: [paper/paper.md · sequential vs equation-oriented comparison paragraph](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/paper/paper.md), [turboflow/axial_turbine/performance_analysis.py · compute_single_operation_point](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py), [turboflow/axial_turbine/choking_criterion.py · evaluate_choking](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/choking_criterion.py)
- Use in training: Do not wrap the internal iterations of a sim (equilibrium, trim, choking) in outer iterations - merge them as residuals into one Newton-family solve to cut function evaluations per step
- Pitfalls: With bad initial values the large coupled system fails as a whole, so an initial-value strategy (reuse, LHS) is needed as a pair
- Pitfalls: The choking condition must also be put in as a residual equation, and the set of independent variables differs per model

```
# paper.md: sequential formulation ... multiple nested iterations ...
# unreliable convergence and prolonged execution times ...
# equation-oriented formulation solves a larger set of equations simultaneously
```

