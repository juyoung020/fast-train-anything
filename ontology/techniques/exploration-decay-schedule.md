# Decay exploration coefficients (UCB kappa, EI xi) (`exploration-decay-schedule`)

- Category: `convergence-control`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Decay of UCB kappa and EI xi exploration coefficients

## Cases

### [bayesian-optimization/BayesianOptimization](../../analyses/bayesian-optimization__BayesianOptimization.md)

- Evidence: [bayes_opt/acquisition.py · UpperConfidenceBound(kappa=2.576, exploration_decay, exploration_decay_delay)](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/acquisition.py)
- Use in training: Allocate HPO budget as exploration early, exploitation late.

