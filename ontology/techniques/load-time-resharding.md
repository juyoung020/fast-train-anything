# Save with parallelism-agnostic tensor shard metadata, auto-reshard to the new parallel config at load (`load-time-resharding`)

- Category: `data-pipeline`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: Save with parallelism-independent tensor shard metadata; on load, automatically reshard to the new parallel config

## Cases

### [ByteDance-Seed/ByteCheckpoint](../../analyses/ByteDance-Seed__ByteCheckpoint.md)

- Evidence: [bytecheckpoint/planner/fsdp/fsdp_planner.py · FSDP load planner](https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/planner/fsdp/fsdp_planner.py), [demo/fsdp_save_reshard.py · Save on 8 GPUs -> resume on 4 GPUs](https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/demo/fsdp_save_reshard.py)
- Effect: claim: Load up to 8.80x faster; source: https://arxiv.org/abs/2407.20143; conditions: paper
- Use in training: Removes conversion scripts when resuming with a different GPU count after a failure, or moving training checkpoints straight into eval/RL setups.

