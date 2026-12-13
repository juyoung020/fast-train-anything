# automl/SMAC3

## Overview
A Bayesian-optimization-based HPO package (1.3k stars, Python, BSD). The key is not compute-kernel optimization but speed techniques that reduce "how many training runs and how long to run them". Use as is for searching RL and ML training settings.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None (no quantitative numbers) | README.md | Only trajectory plots across versions (benchmark/report) |

## Techniques
1. **Successive halving/Hyperband**: `smac/intensifier/successive_halving.py::_compute_configs_and_budgets_for_stages`. Number of stages = floor(log_eta(max/min)); the number of configurations is divided by eta each stage and the budget multiplied by eta. Pitfall: losing late-blooming configurations, and only one seed when using the budget.
2. **Racing**: `intensifier.py::Intensifier.__iter__`: a challenger starts at N=1 and, if it may beat the incumbent, gets N*2 instances/seeds. `max_config_calls=3`.
3. **Amortized surrogate retraining**: `main/config_selector.py` `retrain_after=8`.
4. **Random configuration interleaving**: `random_design/probability_design.py`, to avoid being trapped by a constant-prediction surrogate.
5. **Vectorized local search**: `acquisition/maximizer/local_search.py::_search`, neighbors gathered 2→64 at a time for batched acquisition evaluation, duplicate neighbors skipped with a visited-value set, starting points split with joblib loky.
6. **dask asynchronous parallelism**: `runner/dask_runner.py` `wait(FIRST_COMPLETED)` then submit, data distributed beforehand with scatter.
7. **Parallel RF tree prediction**: `model/random_forest/random_forest.py` `Parallel(require="sharedmem")`, variance across trees used as uncertainty.
8. **Log-scale cost**: `runhistory/encoder/log_scaled_encoder.py`.

Use in training: with budget = training steps and seed = instance, running Hyperband + dask (1 worker per GPU) reduces both total training volume and waiting time.

## Verification and measurement
- pytest CI. `benchmark/src/benchmark.py` compares the same task per version by number of trials and wall-clock trajectory.

## Anti-patterns
- Using SH as is on problems where the rank correlation between short-budget and final rankings is low (late-blooming policies) loses good configurations: make min_budget large enough.

## Sources
- https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/intensifier/successive_halving.py
- https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/intensifier/intensifier.py
- https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/main/config_selector.py
- https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/acquisition/maximizer/local_search.py
- https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/runner/dask_runner.py
- https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/model/random_forest/random_forest.py
