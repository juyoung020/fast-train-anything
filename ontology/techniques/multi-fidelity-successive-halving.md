# Successive halving (SH) and Hyperband eliminate most configs at small budget (`multi-fidelity-successive-halving`)

- Category: `hyperparameter-optimization`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Successive halving (SH) / Hyperband eliminate most configs at small budgets

## Cases

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- Evidence: [smac/intensifier/successive_halving.py · SuccessiveHalving._compute_configs_and_budgets_for_stages](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/intensifier/successive_halving.py), [smac/intensifier/hyperband.py · Hyperband](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/intensifier/hyperband.py)
- Use in training: In RL/ML hyperparameter search set budget = training steps; with eta=3 only 1/3 advance to the next budget each stage, greatly cutting total training.
- Pitfalls: budget is user-defined (epochs, steps, etc.). If short-budget ranking correlates poorly with long-budget ranking (late bloomers), good configs are dropped early
- Pitfalls: Only one seed supported when using budgets (ValueError)
- Pitfalls: incumbent_selection defaults to highest_observed_budget, chosen so a low-budget best is not mistaken for the answer

```
max_iter = int(np.floor(np.log(max_budget / min_budget) / np.log(eta)))
n_initial_challengers = math.ceil((eta**max_iter) * (s_max + 1) / (max_iter + 1))
n_configs_ = np.floor(n_initial_challengers * np.power(eta, -np.linspace(0, max_iter, max_iter + 1)))
budgets = (max_budget * np.power(eta, -np.linspace(max_iter, 0, max_iter + 1))).tolist()
```

