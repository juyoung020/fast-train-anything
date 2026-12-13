# Pack many small files into large tar shards for sequential-only reads, distribute shards to nodes and workers via islice (`sharded-sequential-io`)

- Category: `data-pipeline`
- Bottleneck: `dataloader-stall`, `latency-bound`
- Repositories: 1

Also known as: Bundle many small files into large tar shards for sequential reads only, and distribute shards to nodes and workers with islice

## Cases

### [webdataset/webdataset](../../analyses/webdataset__webdataset.md)

- Evidence: [src/webdataset/shardlists.py · split_by_node / split_by_worker](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/shardlists.py), [src/webdataset/tariterators.py · tar stream iterator](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/tariterators.py)
- Use in training: Bundle offline-RL and imitation-learning trajectories into shards of hundreds of MB and read them at sequential bandwidth even from remote storage or HDD
- Pitfalls: If shards are fewer than (nodes x workers), some workers idle, and per-rank sample counts differ causing imbalance at epoch end
- Pitfalls: Use resampled (sampling with replacement) to make an infinite stream with no epoch notion and avoid imbalance

```
yield from islice(src, rank, None, world_size)      # split_by_node
yield from islice(src, worker, None, num_workers)   # split_by_worker
```

