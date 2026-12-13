# Periodic eval by step interval not wall time, on an unbiased sample instead of the full set; eval batch >= train batch (no stored activations) (`sampled-periodic-eval-set`)

- Category: `postprocessing-reduction`
- Bottleneck: `gpu-idle`, `postprocessing-cost`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Periodic eval by step interval not time interval, on an unbiased sample instead of the full eval set; eval batch at least the training batch (no activation storage needed)

## Cases

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- Evidence: [README.md · Setting up periodic evaluations](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md), [README.md · Choosing a sample for periodic evaluation](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- Use in training: Instead of hundreds of validation matches, run a fixed sample of matches at step intervals to cut eval time that stalls training.
- Pitfalls: first check that sample performance does not skew from the full eval set
- Pitfalls: too small a sample drowns in label noise; reusing the same sample overfits the eval set
- Pitfalls: time-interval eval makes curves hard to interpret under preemption/network delays

```
the batch size used to perform evaluations should be *at least* as large as the
batch size used for training because model activations don't need to be
maintained during evaluation
```

