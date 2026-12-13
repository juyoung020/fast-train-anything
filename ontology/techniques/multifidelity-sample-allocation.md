# Optimally allocate samples per fidelity from model cost and correlation (MFMC closed form) (`multifidelity-sample-allocation`)

- Category: `problem-structure`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Optimally allocate sample counts per fidelity from model costs and correlations (MFMC closed form)

## Cases

### [nasa/MXMCPy](../../analyses/nasa__MXMCPy.md)

- Evidence: [mxmc/optimizers/mfmc.py · MFMC._calculate_sample_ratios, _model_indices_are_consistent](https://github.com/nasa/MXMCPy/blob/5b5d0d74106f8701d951d00aa64a8b06d0dc8666/mxmc/optimizers/mfmc.py)
- Use in training: Estimate policy evaluation and expected reward together with an accurate (expensive) sim and a fast approximate (cheap) sim to reduce variance at the same budget (control variates).
- Pitfalls: If the correlation-order and cost-ratio conditions cannot be met, InconsistentModelError - search subsets with model_selection
- Pitfalls: The covariance must be estimated from pilot samples, and that cost is also budget

```
sample_ratios = np.sqrt(self._ordered_cost[0]
                        * (self._ordered_agg_corr[1:-1] ** 2 - self._ordered_agg_corr[2:] ** 2)
                        / (self._ordered_cost[1:] * (1 - self._ordered_agg_corr[1] ** 2)))
```

