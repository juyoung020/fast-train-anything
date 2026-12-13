# Assign tensors replicated on all ranks (DDP params, etc.) to the single rank with the lowest write load for distributed saving (`replicated-tensor-dedup-save`)

- Category: `data-pipeline`
- Bottleneck: `communication`, `load-imbalance`, `network-bandwidth`, `postprocessing-cost`
- Repositories: 2

Also known as: Assign a tensor replicated on all ranks (DDP parameters etc.) to the single rank with the lowest write load for distributed storage / Only one rank saves data-parallel replicated tensors (dedup in the global plan) + save-plan cache

## Cases

### [ByteDance-Seed/ByteCheckpoint](../../analyses/ByteDance-Seed__ByteCheckpoint.md)

- Evidence: [bytecheckpoint/planner/default_planner.py · create_global_plan (dedup_tensors) / create_plan_cache_key / cache_plan_meta](https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/planner/default_planner.py)
- Use in training: Eliminates per-save global planning (collectives) and duplicate writes.
- Pitfalls: Plan cache key must change when model structure or sharding changes (state_dict-based key)

### [meta-pytorch/torchsnapshot](../../analyses/meta-pytorch__torchsnapshot.md)

- Evidence: [torchsnapshot/partitioner.py · partition_write_reqs / _assign_to_rank_with_least_load](https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/partitioner.py)
- Use in training: In data-parallel checkpoints, do not write the same weights N times - have the ranks split the writes

```
"""Given a list of write loads for each rank, assign new write load to rank with smallest load."""
chosen_rank = min(ranks_to_choose, key=lambda rank: rank_to_size[rank])
```

