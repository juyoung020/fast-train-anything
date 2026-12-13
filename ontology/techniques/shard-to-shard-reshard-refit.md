# M-to-N reshard refit: training ranks send only their shard, generation ranks receive only the bytes of their (differently parallelized) shard (`shard-to-shard-reshard-refit`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `memory-capacity`
- Repositories: 1

Also known as: M-to-N reshard refit where each training rank sends only its own shard and each generation rank receives only the bytes of its own (differently parallelized) shard

## Cases

### [NVIDIA-NeMo/RL](../../analyses/NVIDIA-NeMo__RL.md)

- Evidence: [docs/design-docs/nccl-reshard-refit.md · nccl_reshard_refit (refit_transport=nccl_reshard, NRL_REFIT_NUM_STREAMS)](https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/nccl-reshard-refit.md)
- Use in training: In disaggregated RL where training and generation parallelism differ, reduces weight-sync bytes and peak memory
- Pitfalls: The default non-colocated transfer broadcasts every full tensor to every generation rank - slow and memory-heavy
- Pitfalls: Quantized sources are sent as logical BF16 and the receiver quantizes to local FP8
- Pitfalls: Explicit parameter sync before refit picks up optimizer updates that were waiting on the next overlapped all-gather
- Pitfalls: Per-generation-PP bulk reshards are overlapped with 2 CUDA streams (default)

