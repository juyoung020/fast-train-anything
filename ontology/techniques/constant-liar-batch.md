# Treat RUNNING trials as bad values so parallel workers do not propose the same neighborhood (on by default) (`constant-liar-batch`)

- Category: `gradient-free`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Async parallel proposals via Constant Liar / Treat running (RUNNING) trials as bad values so parallel workers do not propose the same neighborhood (on by default)

## Cases

### [bayesian-optimization/BayesianOptimization](../../analyses/bayesian-optimization__BayesianOptimization.md)

- Evidence: [bayes_opt/acquisition.py · ConstantLiar.suggest / _remove_expired_dummies](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/acquisition.py), [examples/async_optimization.py · BayesianOptimizationHandler (tornado server + worker threads)](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/examples/async_optimization.py)
- Use in training: When running training jobs on several GPUs concurrently, insert fake objective values at in-flight points so the same point is not proposed again.
- Pitfalls: Fake points of finished evaluations are matched to real points with np.isclose(rtol, atol) and removed; they linger if workers round proposed values

```
dummy_target = target_space.target.max()     # strategy min/mean/max/float
for dummy in self.dummies:
    dummy_target_space.register(dummy, dummy_target)
self._fit_gp(gp=gp, target_space=dummy_target_space)
```

### [optuna/optuna](../../analyses/optuna__optuna.md)

- Evidence: [optuna/samplers/_tpe/sampler.py · TPESampler.__init__ (constant_liar=True)](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/samplers/_tpe/sampler.py)
- Use in training: Prevent duplicate proposals when running HPO on several GPUs at once.
- Pitfalls: 'Zombie' RUNNING trials left by abnormal termination also become something to avoid - handle them as FAIL with the RDB heartbeat

