# Separate frequent local (host RAM, local disk) checkpoints from rare persistent ones; recover from replicas on other slices on failure (`multi-tier-emergency-checkpoint`)

- Category: `postprocessing-reduction`
- Bottleneck: `postprocessing-cost`, `straggler`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Ramdisk local checkpoints (frequent) + GCS persistence (rare), ramdisk ~ 2x(params x 12B/host count) / Separate frequent local (host RAM, local disk) checkpoints from rare persistent ones; on failure recover from another slice's replica

## Cases

### [google/orbax](../../analyses/google__orbax.md)

- Evidence: [checkpoint/orbax/checkpoint/experimental/emergency/checkpoint_manager.py · CheckpointManager / LocalCheckpointManager](https://github.com/google/orbax/blob/08d5f342b44e6d1f874a81ad51d34ee349633da4/checkpoint/orbax/checkpoint/experimental/emergency/checkpoint_manager.py), [checkpoint/orbax/checkpoint/experimental/emergency/multi_tier_checkpointing/replicator_checkpoint_manager.py · ReplicatorCheckpointManager](https://github.com/google/orbax/blob/08d5f342b44e6d1f874a81ad51d34ee349633da4/checkpoint/orbax/checkpoint/experimental/emergency/multi_tier_checkpointing/replicator_checkpoint_manager.py)
- Use in training: Long training uses two-tier checkpoints (frequent local + infrequent remote) to reduce both save cost and lost time
- Pitfalls: Experimental (docs warn against use without approval)

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/checkpointing_solutions/emergency_checkpointing.md · ramdisk sizing](https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/checkpointing_solutions/emergency_checkpointing.md)
- Use in training: Make recovery points denser

