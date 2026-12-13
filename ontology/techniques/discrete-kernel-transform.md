# Round and one-hot transform integer/categorical variables inside the kernel (`discrete-kernel-transform`)

- Category: `problem-structure`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Round/one-hot integer and categorical variables inside the kernel

## Cases

### [bayesian-optimization/BayesianOptimization](../../analyses/bayesian-optimization__BayesianOptimization.md)

- Evidence: [bayes_opt/parameter.py · IntParameter.kernel_transform (np.round), CategoricalParameter](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/parameter.py), [bayes_opt/bayesian_optimization.py · wrap_kernel(Matern(nu=2.5), transform=self._space.kernel_transform)](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/bayesian_optimization.py)
- Use in training: Keep integer hyperparameters continuous but let the GP see a step function, reducing duplicate proposals.

