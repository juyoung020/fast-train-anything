# Estimate gradient from one random direction on the hypersphere regardless of dimension (2 evaluations) (`spsa-single-perturbation-gradient`)

- Category: `gradient-free`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Estimate gradient from one random direction on the hypersphere regardless of dimension (2 evals)

## Cases

### [idaholab/raven](../../analyses/idaholab__raven.md)

- Evidence: [ravenframework/Optimizers/gradients/SPSA.py · SPSA.chooseEvaluationPoints](https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Optimizers/gradients/SPSA.py)
- Use in training: For expensive high-dimensional hyperparameter/reward-coefficient tuning, get a direction from 2 evals instead of finite differences (2N).
- Pitfalls: Noisy, so use with adaptive steps and persistence-based convergence checks

```
perturb = np.atleast_1d(randomUtils.randPointsOnHypersphere(self.N))
```

