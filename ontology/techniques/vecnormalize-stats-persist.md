# Save and reload VecNormalize observation/reward normalization stats (consistent eval and resume) (`vecnormalize-stats-persist`)

- Category: `training-loop`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Save/reload VecNormalize observation/reward normalization statistics (consistency for eval and resume)

## Cases

### [DLR-RM/rl-baselines3-zoo](../../analyses/DLR-RM__rl-baselines3-zoo.md)

- Evidence: [rl_zoo3/exp_manager.py · _maybe_normalize / SaveVecNormalizeCallback](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/exp_manager.py)
- Use in training: If normalization statistics are not saved with the model, resume and eval results differ.
- Pitfalls: Statistics updates must be disabled in the eval environment

