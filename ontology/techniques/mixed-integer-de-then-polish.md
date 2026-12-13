# Mixed-integer spaces: seeded differential evolution, then local polish of continuous variables only (`mixed-integer-de-then-polish`)

- Category: `algo-selection`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: For mixed-integer spaces, seeded differential evolution then local refinement of continuous variables only

## Cases

### [bayesian-optimization/BayesianOptimization](../../analyses/bayesian-optimization__BayesianOptimization.md)

- Evidence: [bayes_opt/acquisition.py · _smart_minimize (DifferentialEvolutionSolver, polish=False, init=xinit, continuous_acq)](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/acquisition.py)
- Use in training: In HPO mixing batch size/layer count (integer) and learning rate (continuous), handle discrete parts by evolution and continuous by gradients.
- Pitfalls: Initial population 15 x dims, leading part replaced by top points of the random scan

