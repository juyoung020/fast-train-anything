# Temporary checkpoints at a min time interval (save_interval) plus step-policy permanent checkpoints; delete old temporaries (`time-and-step-checkpoint-policy`)

- Category: `postprocessing-reduction`
- Bottleneck: `postprocessing-cost`, `serialization`
- Repositories: 1

Also known as: Temporary checkpoints at a minimum time interval (save_interval) together with permanent step-policy checkpoints, deleting old temporary ones

## Cases

### [marin-community/levanter](../../analyses/marin-community__levanter.md)

- Evidence: [src/levanter/checkpoint.py · Checkpointer (save_interval, step_policies, keep_params)](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/checkpoint.py)
- Use in training: Limit checkpoint frequency by wall clock to fix the save-cost fraction.

