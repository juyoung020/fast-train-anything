# Handle evaluation budget and domain errors as explicit exceptions (`eval-budget-domain-error`)

- Category: `convergence-control`
- Bottleneck: `correctness-risk`, `wallclock-eval-cost`
- Repositories: 1

## Cases

### [turbo-sim/pysolver_view](../../analyses/turbo-sim__pysolver_view.md)

- Evidence: [src/pysolver_view/roots/solvers/evaluation.py · ModelEvaluator.residual](https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/src/pysolver_view/roots/solvers/evaluation.py)
- Use in training: When exploring parameter regions where a simulator gives NaN, cut off quickly by distinguishing budget exhaustion and domain failure instead of silent divergence.
- Pitfalls: Only non-finite residuals and an explicit DomainError are treated as domain failures, with programming errors propagated as is

```
if self.nfev >= self.max_nfev:
    raise BudgetExhausted
if not np.all(np.isfinite(values)):
    raise DomainError("Nonfinite residual at model evaluation.")
```

