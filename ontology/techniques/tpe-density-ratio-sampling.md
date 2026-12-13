# TPE: build two Parzen densities from top-γ (10%, max 25) good/bad trials and pick the max l(x)/g(x) candidate (of 24) (`tpe-density-ratio-sampling`)

- Category: `hyperparameter-optimization`
- Bottleneck: `developer-time`, `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Script tuning the searcher's own hyperparameters with hyperopt TPE / TPE - build two Parzen densities from the good/bad trials by top-gamma fraction (10%, at most 25) and pick the candidate maximizing l(x)/g(x) (out of 24)

## Cases

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- Evidence: [benchmarks/hyperparamopt.py · fmin(..., algo=tpe.suggest)](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/benchmarks/hyperparamopt.py), [benchmarks/space.py · space](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/benchmarks/space.py)
- Use in training: Set defaults of search algorithms with TPE over a suite of benchmark problems.

### [optuna/optuna](../../analyses/optuna__optuna.md)

- Evidence: [optuna/samplers/_tpe/sampler.py · default_gamma](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/samplers/_tpe/sampler.py), [optuna/samplers/_tpe/sampler.py · TPESampler._sample](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/samplers/_tpe/sampler.py)
- Use in training: When one evaluation is as expensive as one RL training run, find a good lr, entropy coefficient and so on within a few dozen runs.
- Pitfalls: Random during n_startup_trials (10) - with a very small budget TPE gives no gain
- Pitfalls: Default multivariate behavior (multivariate TPE) - use group=True for conditional search spaces
- Pitfalls: default_weights - trials older than 25 get linearly lowered weights (recent ones favored)

```
def default_gamma(x: int) -> int:
    return min(math.ceil(0.1 * x), 25)
samples_below = mpe_below.sample(self._rng.rng, self._n_ei_candidates)
acq_func_vals = self._compute_acquisition_func(samples_below, mpe_below, mpe_above)
```

