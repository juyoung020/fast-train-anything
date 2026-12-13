# Slice a shard replicated across devices along a divisible axis by replica count so each replica moves only one piece to host for saving (`replica-parallel-save`)

- Category: `postprocessing-reduction`
- Bottleneck: `load-imbalance`, `pcie-transfer`, `postprocessing-cost`
- Repositories: 1

Also known as: Slice shards replicated across devices along a divisible axis by replica count so each replica moves only one piece to host and saves it

## Cases

### [google/orbax](../../analyses/google__orbax.md)

- Evidence: [checkpoint/orbax/checkpoint/v0/_src/serialization/replica_slices.py · calculate_replica_parallel_axis_and_local_shape / get_replica_slices](https://github.com/google/orbax/blob/08d5f342b44e6d1f874a81ad51d34ee349633da4/checkpoint/orbax/checkpoint/v0/_src/serialization/replica_slices.py)
- Use in training: Every GPU saves 1/N of data-parallel replicated weights, cutting D2H and write time to 1/N
- Pitfalls: Falls back to single-replica saving if pieces are smaller than min_slice_bytes (avoids many small I/Os)
- Pitfalls: Slicing small arrays in pinned_host memory may hang; only when multiple of 1024 elements and last axis multiple of 128 (temporary workaround)

```
axis = next(axis_index for axis_index, axis_size in enumerate(shard_shape)
            if axis_size % replica_count == 0)
local_shape = tuple(axis_size // (replica_count if axis_index == axis else 1)
                    for axis_index, axis_size in enumerate(shard_shape))
```

