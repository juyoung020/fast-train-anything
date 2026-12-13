# Initialize max_train_steps with the step count of the fastest run that perfectly fits the training set in a constant-lr grid sweep (`lr-sweep-max-steps-estimate`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: In a constant-lr grid sweep, use the step count of the trial that 'perfectly fits' the training set fastest as the initial max_train_steps

## Cases

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- Evidence: [README.md · Algorithm for picking an initial candidate for max_train_steps using a learning rate sweep](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- Use in training: Instead of picking training length arbitrarily, bound it with one short sweep and fix later experiment budgets.
- Pitfalls: strong augmentation/regularization makes 'perfect fit' take long, overestimating steps
- Pitfalls: lr decay schedules are tightly coupled to training length; retune when steps change

