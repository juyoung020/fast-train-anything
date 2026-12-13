# Iterators have get_state/set_state and pass state to worker processes for deterministic resume (`checkpointable-loader-state`)

- Category: `data-pipeline`
- Bottleneck: `correctness-risk`
- Repositories: 2

Also known as: Save a state snapshot (monotonic index version) per iterator node to resume the data loader from the middle

## Cases

### [google/grain](../../analyses/google__grain.md)

- Evidence: [grain/_src/python/dataset/transformations/process_prefetch.py · set_state_queue / it.get_state()](https://github.com/google/grain/blob/755f33b89d3138132e11642a4a192fbf587c8f08/grain/_src/python/dataset/transformations/process_prefetch.py)
- Use in training: Save data loader state together with model checkpoints

### [meta-pytorch/data](../../analyses/meta-pytorch__data.md)

- Evidence: [torchdata/nodes/snapshot_store.py · snapshot_store](https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/snapshot_store.py), [torchdata/nodes/pin_memory.py · snapshot_frequency / MonotonicIndex](https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/pin_memory.py)
- Use in training: On long-training interruption and resume, restore down to the data position
- Pitfalls: A high snapshot_frequency costs more, a low one increases reprocessed samples on resume

