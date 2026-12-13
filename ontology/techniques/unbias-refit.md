# After fixing the support set, remove coefficient bias with unregularized least squares (`unbias-refit`)

- Category: `convergence-control`
- Bottleneck: `numerical-drift`
- Repositories: 1

Also known as: Remove coefficient bias with unregularized least squares after fixing the support

## Cases

### [dynamicslab/pysindy](../../analyses/dynamicslab__pysindy.md)

- Evidence: [pysindy/optimizers/base.py · BaseOptimizer._unbias](https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/optimizers/base.py)
- Use in training: Select via regularization, then refit to recover predictive accuracy (separate selection from estimation).

