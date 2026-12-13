# Early stop on loss/complexity condition (user Julia function), timeout and max_evals budgets (`early-stop-condition`)

- Category: `convergence-control`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Early stopping via loss/complexity condition expressions (user Julia functions), timeout and max_evals budgets

## Cases

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- Evidence: [pysr/sr.py · early_stop_condition, timeout_in_seconds, max_evals](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py)
- Use in training: Stop training on target-metric/budget conditions instead of a fixed iteration count.

```
"f(loss, complexity) = (loss < 0.1) && (complexity < 10)"
```

