# Group batched writes into one version: large data files + B+tree index instead of thousands of small objects (`ocdbt-aggregated-checkpoint-files`)

- Category: `data-pipeline`
- Bottleneck: `network-bandwidth`, `serialization`
- Repositories: 1

Also known as: Group batched writes into one version as large data files + B+tree index instead of thousands of small objects

## Cases

### [google/tensorstore](../../analyses/google__tensorstore.md)

- Evidence: [tensorstore/kvstore/ocdbt/index.rst · OCDBT concepts](https://github.com/google/tensorstore/blob/7b7b6b1d427907b854a6d16158caa41a3d9a83e8/tensorstore/kvstore/ocdbt/index.rst), [tensorstore/kvstore/ocdbt/btree_writer.h · BtreeWriter](https://github.com/google/tensorstore/blob/7b7b6b1d427907b854a6d16158caa41a3d9a83e8/tensorstore/kvstore/ocdbt/btree_writer.h)
- Use in training: Lower checkpoint save QPS and latency

