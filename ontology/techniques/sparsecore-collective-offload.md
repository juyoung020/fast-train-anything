# Offload collectives to SparseCore (v7x), pinning EP token traffic to SC0 and FSDP to SC1 for separate queues (`sparsecore-collective-offload`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `lock-contention`
- Repositories: 1

Also known as: Offload collectives to the SparseCore (v7x), pinning EP token communication to SC0 and FSDP to SC1 to separate queues; continuation fusion on v5p/v6e

## Cases

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/benchmark_and_performance.md · Communication overlaps](https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/benchmark_and_performance.md), [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/batch_split.md · batch_split_ep_sparse_core_id](https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/batch_split.md)
- Use in training: Split work onto a communication-dedicated engine to free the TensorCore

