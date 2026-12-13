# Greedily combine producer-consumer and sibling node fusions in order of memory-access bytes saved (`fusion-by-saved-bytes`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-bandwidth`, `memory-roundtrip`
- Repositories: 1

Also known as: Greedily combine producer-consumer and sibling-node fusions in order of saved memory-access bytes score

## Cases

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- Evidence: [torch/_inductor/scheduler.py · Scheduler.fuse_nodes_once / Scheduler.score_fusion_memory](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/scheduler.py), [torch/_inductor/config.py · max_fusion_size / score_fusion_memory_threshold](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py)
- Use in training: Leave chains of elementwise ops such as rewards, observations and normalization to torch.compile and they fuse into one kernel, cutting HBM round trips. When writing by hand, also set fusion priority by 'shared buffer bytes'
- Pitfalls: max_fusion_size=64 node cap, and sibling fusion is blocked if the shared-data score is below score_fusion_memory_threshold (10) - unconditional fusion raises register pressure and recomputation
- Pitfalls: fusion_prevent_too_many_reads_and_writes rejects a fusion if the number of unique input/output buffers after fusion exceeds a threshold (prevents explosion of kernel arguments and registers)

```
The first term in our fusion score that estimates number of saved
memory operations.
1. If nodes share exact memory deps (same buffer + same indexing), return
   the sum of shared dep sizes (original behavior).
2. ... same-buffer reads with different indexing ...
   High overlap (>50%) suggests good cache locality benefit from fusion
```

