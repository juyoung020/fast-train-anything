# Quadratic surrogate + Kendall τ test to cut true evaluations (lq-CMA-ES) (`surrogate-rank-gate`)

- Category: `surrogate-optimization`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Quadratic surrogate + Kendall τ check to reduce real evaluations (lq-CMA-ES)

## Cases

### [CMA-ES/pycma](../../analyses/CMA-ES__pycma.md)

- Evidence: [cma/fitness_models.py · SurrogatePopulation, SurrogatePopulationSettings](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/fitness_models.py)
- Use in training: In HPO where one evaluation is one training run, train only part of the population for real and rank the rest with a quadratic regression model, validating trust via rank correlation.
- Pitfalls: If τ between model ranking and true ranking is below 0.85, evaluate more points for real - data decides how much to trust the surrogate

```
tau_truth_threshold = 0.85  # tau between model and ground truth
min_evals_percent = 2  # eval int(1 + min_evals_percent / 100) unconditionally
# the model is linear at first, then diagonal, then full
```

