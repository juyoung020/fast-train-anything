# Run a fixed step count to the end keeping the best N checkpoints and choose afterward (no active early stopping) (`retrospective-best-checkpoint`)

- Category: `training-loop`
- Bottleneck: `developer-time`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Run to a fixed step count keeping the best N checkpoints and choose afterwards (no active early stopping needed)

## Cases

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- Evidence: [README.md · Saving checkpoints and retrospectively selecting the best checkpoint](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- Use in training: RL performance oscillates, so keep the best N and select post hoc via deterministic head-to-head matches.
- Pitfalls: if validation performance fluctuates the last checkpoint is not the best

