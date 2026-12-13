# Use the Latin hypercube sample with the smallest residual as the initial guess (`lhs-initial-guess-screening`)

- Category: `warm-start-continuation`
- Bottleneck: `correctness-risk`, `iteration-count`
- Repositories: 1

Also known as: Use the Latin-hypercube sample with the smallest residual as the initial value

## Cases

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- Evidence: [turboflow/axial_turbine/performance_analysis.py · get_initial_guess](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py), [turboflow/axial_turbine/design_optimization.py · init_gradient_based](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/design_optimization.py)
- Use in training: A two-stage strategy of cheaply evaluating only the residual norm before running the solver to pick a start point. Directly usable for choosing sim initial conditions and parameter-estimation start points
- Pitfalls: One residual evaluation is cheap but property (CoolProp) calls grow with the sample count
- Pitfalls: Design optimization uses the same LHS as multistart points

```
heuristic_inputs = latin_hypercube_sampling(bounds, n_samples)
for heuristic_input in heuristic_inputs:
    ...
    residual = problem.residual(x0)
    norm_residuals = np.append(norm_residuals, np.linalg.norm(residual))
heuristic_input = heuristic_inputs[np.nanargmin(norm_residuals)]
```

