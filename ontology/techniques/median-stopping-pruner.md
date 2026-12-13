# Stop when worse than the median of prior trials at the same step (Median/Percentile); Wilcoxon signed-rank pruner for averaging over problem instances (`median-stopping-pruner`)

- Category: `hyperparameter-optimization`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Stop if worse than the intermediate values of earlier trials at the same step (Median/Percentile), and a Wilcoxon signed-rank test pruner for optimizing the mean over problem instances

## Cases

### [optuna/optuna](../../analyses/optuna__optuna.md)

- Evidence: [optuna/pruners/_median.py · MedianPruner](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/pruners/_median.py), [optuna/pruners/_wilcoxon.py · WilcoxonPruner](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/pruners/_wilcoxon.py)
- Use in training: Cut an RL evaluation whose goal is the mean over several seeds and scenarios midway if the setting is already statistically losing.
- Pitfalls: Wilcoxon - the instance evaluation order must be shuffled per trial so it does not overfit to the first instances (docstring)

