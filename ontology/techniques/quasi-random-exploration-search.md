# In exploration phase use quasi-random (low-discrepancy) search instead of Bayesian optimization: non-adaptive, better for parallelism, post-hoc analysis, and search-space redefinition (`quasi-random-exploration-search`)

- Category: `hyperparameter-optimization`
- Bottleneck: `developer-time`, `wallclock-eval-cost`
- Repositories: 1

Also known as: In exploration use quasi-random (low-discrepancy) search instead of Bayesian optimization; non-adaptive, so good for parallelism, post-hoc analysis and redefining the search space

## Cases

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- Evidence: [README.md · Why use quasi-random search instead of more sophisticated black box optimization algorithms during the exploration phase of tuning?](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- Use in training: When fanning reward coefficients and lr sets across many GPUs, no ordering dependency so all can launch at once.
- Pitfalls: for exploration whose goal is 'insight'; BO stated to be better for final performance maximization (exploitation)
- Pitfalls: failed (diverged) trials do not distort the sample distribution, good for mapping infeasible regions

