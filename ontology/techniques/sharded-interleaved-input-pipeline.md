# Split file shards per process (interleave, parallel map, parallel batch, AUTOTUNE) with the batch axis as [devices, per device] (`sharded-interleaved-input-pipeline`)

- Category: `data-pipeline`
- Bottleneck: `dataloader-stall`, `gpu-idle`, `preprocessing-cost`
- Repositories: 1

Also known as: Divide file shards per process (interleave, parallel map, parallel batch, AUTOTUNE) and make the batch axis [num devices, per device]

## Cases

### [waymo-research/waymax](../../analyses/waymo-research__waymax.md)

- Evidence: [waymax/dataloader/dataloader_utils.py · tf_examples_dataset](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/dataloader/dataloader_utils.py)
- Use in training: In data-driven sim (log replay), hide decoding and preprocessing in CPU parallelism to remove accelerator idle
- Pitfalls: deterministic=False is faster but order is nondeterministic
- Pitfalls: The per-host shuffle seed must be folded in with process_index to avoid duplication across hosts

```
files = files.shard(jax.process_count(), jax.process_index())
ds = local_files.interleave(dataset_fn, num_parallel_calls=AUTOTUNE, cycle_length=AUTOTUNE, deterministic=deterministic)
ds = ds.map(preprocess_fn, num_parallel_calls=AUTOTUNE, deterministic=deterministic)
```

