# Robustify sparse models via data bagging and library ensembles (`bagging-ensemble-sparse-regression`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Robust sparse models via data bagging and library ensembles

## Cases

### [dynamicslab/pysindy](../../analyses/dynamicslab__pysindy.md)

- Evidence: [pysindy/optimizers/base.py · EnsembleOptimizer](https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/optimizers/base.py)
- Use in training: Use inclusion probability of identified terms as uncertainty to judge surrogate model trust.
- Pitfalls: Regression cost grows with ensemble size

