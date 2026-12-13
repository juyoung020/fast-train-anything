# On training process failure the agent emergency-persists shared-memory checkpoints; restarted processes load from memory instead of disk (`in-memory-restart-and-breakpoint-persist`)

- Category: `data-pipeline`
- Bottleneck: `straggler`, `wallclock-eval-cost`
- Repositories: 1

Also known as: On training process failure the agent emergency-persists the shared memory checkpoint; restarted processes load from memory instead of disk

## Cases

### [intelligent-machine-learning/dlrover](../../analyses/intelligent-machine-learning__dlrover.md)

- Evidence: [docs/blogs/flash_checkpoint.md · Persist at Break Point and In-Memory Recovery](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/docs/blogs/flash_checkpoint.md), [dlrover/trainer/torch/flash_checkpoint/engine.py · get_state_dict_from_memory](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/dlrover/trainer/torch/flash_checkpoint/engine.py)
- Effect: claim: ~75% of real failures on thousands of GPUs recovered by process restart alone (NCCL faults, network jitter); source: docs/blogs/flash_checkpoint.md; conditions: Ant internal training
- Use in training: Resume in seconds without remote storage reads for the common process-only failures.
- Pitfalls: Nodes with hardware failure lose memory too — cross-node replicas needed

