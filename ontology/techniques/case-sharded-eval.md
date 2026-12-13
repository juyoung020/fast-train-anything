# Split eval cases by (rank, world_size), run, merge result dicts (`case-sharded-eval`)

- Category: `parallelism-data`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Split evaluation cases by (rank, world_size), run, then merge the result dicts

## Cases

### [NVIDIA/physicsnemo-cfd](../../analyses/NVIDIA__physicsnemo-cfd.md)

- Evidence: [physicsnemo/cfd/evaluation/benchmarks/distributed_utils.py · shard_tuple, merge_benchmark_result_shards](https://github.com/NVIDIA/physicsnemo-cfd/blob/06846c9fbc08b8e82551841897b5294f7e5ef82d/physicsnemo/cfd/evaluation/benchmarks/distributed_utils.py)
- Use in training: Split the evaluation dataset across GPUs and merge only the metrics.
- Pitfalls: Keep NaN placeholders for unused UQ metrics (avoids key mismatch when merging)

