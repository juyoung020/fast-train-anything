# Sequential domain reduction (SDR) of the search range on detecting oscillation or drift (`sequential-domain-reduction`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Sequential domain reduction (SDR) via oscillation/shift detection

## Cases

### [bayesian-optimization/BayesianOptimization](../../analyses/bayesian-optimization__BayesianOptimization.md)

- Evidence: [bayes_opt/domain_reduction.py · SequentialDomainReductionTransformer (gamma_osc=0.7, gamma_pan=1.0, eta=0.9, minimum_window)](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/domain_reduction.py)
- Use in training: Late in sim-based tuning, narrow ranges around the optimum to focus the remaining budget.
- Pitfalls: Shrinking too fast cuts off the global optimum; minimum_window sets a floor

```
self.gamma = 0.5 * (self.gamma_pan * (1.0 + self.c_hat) + self.gamma_osc * (1.0 - self.c_hat))
self.contraction_rate = self.eta + np.abs(self.current_d) * (self.gamma - self.eta)
self.r = self.contraction_rate * self.r
```

