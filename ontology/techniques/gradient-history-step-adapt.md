# Step ×1.25 when consecutive gradient directions agree, ÷1.15 when they flip (`gradient-history-step-adapt`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`
- Repositories: 1

## Cases

### [idaholab/raven](../../analyses/idaholab__raven.md)

- Evidence: [ravenframework/Optimizers/stepManipulators/GradientHistory.py · GradientHistory._growth / _shrink](https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Optimizers/stepManipulators/GradientHistory.py)
- Use in training: Auto-tune learning rate of noisy gradient optimization by direction consistency.

