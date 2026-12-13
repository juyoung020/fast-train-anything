# bayesian-optimization/BayesianOptimization

- Commit `ec451235`, Python, MIT, 8.7k stars. Bayesian optimization based on sklearn GP.
- relevance: partial: not a speedup of simulation or training itself, but mathematical optimization material that reduces the number of evaluations in HPO and design search for expensive training runs.

## Speed claims
| Claim | Source |
|---|---|
| None | — |

## Techniques
### 1. Acquisition-function optimization: random scan → multi-start L-BFGS-B (`multistart-acq-optimization`)
```python
x_tries = space.random_sample(n_random)   # 10_000
ys = acq(x_tries)
idxs = np.argsort(ys)[:n_x_seeds]         # n_smart=10
for x_try in x_seeds:
    res = minimize(acq, x_try, bounds=continuous_bounds, method="L-BFGS-B")
```
- Location: `bayes_opt/acquisition.py::_acq_min/_random_sample_minimize/_smart_minimize`.
- For mixed integers, `DifferentialEvolutionSolver(polish=False, init=xinit)` (15×dimension, the front part replaced by the top of the scan), then only continuous variables are polished with `minimize` (`mixed-integer-de-then-polish`).

### 2. Integer and categorical kernel transformation (`discrete-kernel-transform`)
- `IntParameter.kernel_transform = np.round`, `wrap_kernel(Matern(2.5), transform=...)`: the GP sees a step function.

### 3. Constant Liar asynchronous parallelism (`constant-liar-batch`)
- Proposals fit the GP on a copied space where in-progress points (dummies) are given a max/mean/min/constant target. Completed points are removed with `np.isclose`. The example uses a tornado server + worker threads.

### 4. Sequential domain reduction SDR (`sequential-domain-reduction`)
- Stander & Craig method: shrink rate from oscillation (gamma_osc 0.7), panning (gamma_pan 1.0) and eta 0.9, with a `minimum_window` lower bound.

### 5. GP-Hedge, exploration-coefficient decay, evaluation cache
- `GPHedge` softmax gain selection, UCB `kappa=2.576` + `exploration_decay`, `TargetSpace._cache` (point-tuple key).

## Verification and measurement
- `tests/` unit tests (acquisition functions, SDR, constraints, logger), notebook execution tests. No performance benchmark.

## Anti-patterns
- Full copy of `np.concatenate` every `register` (O(n²)).
- Retraining the GP from scratch on every proposal + 5 restarts → impractical beyond several thousand observations.

## Use in training
- Training HPO: with parallel GPUs use Constant Liar, use IntParameter for integer hyperparameters, and SDR in the later part of the budget.

## Sources
- https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/acquisition.py
- https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/target_space.py
- https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/domain_reduction.py
- https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/bayesian_optimization.py
- https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/parameter.py
- https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/examples/async_optimization.py
