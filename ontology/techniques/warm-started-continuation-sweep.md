# In T2 lift-coefficient sweeps reuse the last converged angle of attack as initial guess and on first failure refine only the boundary interval without cold restart (`warm-started-continuation-sweep`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: In T2 lift-coefficient sweeps, reuse the previous converged AoA as initial guess and on first failure refine only the boundary interval without cold restarts

## Cases

### [jxjo/AirfoilEditor](../../analyses/jxjo__AirfoilEditor.md)

- Evidence: [airfoileditor/model/nf_driver.py · Neuralfoil_Evaluator._predict_T2](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/nf_driver.py)
- Use in training: In parametric sweeps or sequential trims, chain neighboring solutions as initial values and stop immediately on detecting non-convergent regions to avoid wasted evaluations.
- Pitfalls: On non-monotonic curves (post-stall), the stop-at-first-failure policy can slightly underestimate physical cl_max

```
for cl_target in cl_targets:
    solution = cls._solve_T2_point(kulfan_parameters, meta, model_size, float(cl_target), alpha_guess=alpha_guess)
    if solution is None:
        failed_cl = float(cl_target)
        break
```

