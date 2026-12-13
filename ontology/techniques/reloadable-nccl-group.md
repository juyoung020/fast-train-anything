# On offload, destroy NCCL process groups and recreate on reload (wrapping dist.new_group) (`reloadable-nccl-group`)

- Category: `gpu-residency`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: Destroy NCCL process groups on offload and recreate them on reload (wrapping dist.new_group)

## Cases

### [THUDM/slime](../../analyses/THUDM__slime.md)

- Evidence: [docs/en/blogs/release_v0.1.0.md · How to Offload NCCL (ReloadableProcessGroup)](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/blogs/release_v0.1.0.md)
- Use in training: Empty even communication buffers during the rollout phase and turn them into KV cache
- Pitfalls: The first communication of each iteration is slightly slower from group recreation
- Pitfalls: NCCL buffers of MoE multi-parallel groups can take over 10GB

