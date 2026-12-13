# Optuna TPE (multivariate) + Median/SuccessiveHalving pruning; periodic evaluation during training stops bad trials early (`optuna-pruned-hpo`)

- Category: `hyperparameter-optimization`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

## Cases

### [DLR-RM/rl-baselines3-zoo](../../analyses/DLR-RM__rl-baselines3-zoo.md)

- Evidence: [rl_zoo3/exp_manager.py · _create_sampler / _create_pruner / objective](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/exp_manager.py), [rl_zoo3/callbacks.py · TrialEvalCallback](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/callbacks.py)
- Use in training: In RL hyperparameter search, cut weak trials via mid-learning-curve evaluation to see more configs on the same budget.
- Pitfalls: Median pruning is off for the first 1/3 of n_evaluations (n_warmup_steps) - prevents cutting slow starters
- Pitfalls: Reported value is the recent mean reward (not the best; code comment shows deliberation)

```
sampler = TPESampler(n_startup_trials=self.n_startup_trials, seed=self.seed, multivariate=True)
pruner = SuccessiveHalvingPruner(min_resource=1, reduction_factor=4, min_early_stopping_rate=0)
pruner = MedianPruner(n_startup_trials=self.n_startup_trials, n_warmup_steps=self.n_evaluations // 3)
...
self.trial.report(self.last_mean_reward, self.eval_idx)
if self.trial.should_prune(): ...
```

