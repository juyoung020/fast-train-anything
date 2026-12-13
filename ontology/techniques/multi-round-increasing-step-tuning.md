# Under compute limits, round 1 explores widely with ~10%-length short runs; round 2 runs only a few good points at full length (`multi-round-increasing-step-tuning`)

- Category: `hyperparameter-optimization`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Under compute limits, round 1 is broad with short trials (~10% of real length), round 2 runs only a few good points at full length

## Cases

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- Evidence: [README.md · Deciding how long to train when training is compute-bound](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md), [README.md · Round 1](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- Use in training: If one trial takes hours, filter architecture/reward candidates with short trials and run only the final 2-3 long.
- Pitfalls: short-horizon bias; lr/decay results from short trials transfer poorly to long trials
- Pitfalls: beware stretching the lr schedule shape unchanged between rounds

