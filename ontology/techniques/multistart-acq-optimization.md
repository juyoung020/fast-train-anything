# Large random sample, then multi-start L-BFGS-B from the top seeds (`multistart-acq-optimization`)

- Category: `gradient-based`
- Bottleneck: `algorithmic-complexity`, `iteration-count`
- Repositories: 1

Also known as: Large random sample -> multi-start L-BFGS-B from top seeds

## Cases

### [bayesian-optimization/BayesianOptimization](../../analyses/bayesian-optimization__BayesianOptimization.md)

- Evidence: [bayes_opt/acquisition.py · AcquisitionFunction._acq_min / _random_sample_minimize / _smart_minimize](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/acquisition.py)
- Use in training: For HPO acquisition functions (cheap but multimodal), pick good starts with a vectorized random scan and refine with local optimization.
- Pitfalls: L-BFGS-B uses numerical differentiation, d+1 GP predictions per dimension d; expensive in high dimensions (estimated)

```
x_tries = space.random_sample(n_random)      # default 10_000, one vectorized evaluation
ys = acq(x_tries)
idxs = np.argsort(ys)[:n_x_seeds]            # default n_smart=10
for x_try in x_seeds:
    res = minimize(acq, x_try, bounds=continuous_bounds, method="L-BFGS-B")
```

