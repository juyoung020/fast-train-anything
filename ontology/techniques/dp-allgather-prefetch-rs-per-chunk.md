# Prefetch ZeRO all-gather at iteration start overlapped with data loading, reduce-scatter immediately after each model chunk's backward (`dp-allgather-prefetch-rs-per-chunk`)

- Category: `communication-overlap`
- Bottleneck: `communication`
- Repositories: 1

Also known as: Prefetch the ZeRO all-gather at the start of the iteration overlapped with data loading, and the reduce-scatter immediately after each model chunk's backward

## Cases

### [ref/bytedance](../../analyses/ref__bytedance.md)

- Evidence: [https://arxiv.org/abs/2402.15627 · Data parallelism overlap](https://arxiv.org/abs/2402.15627)
- Effect: claim: Communication time 1/(2·vpp_size), cumulative +11.8% MFU; source: https://arxiv.org/abs/2402.15627; conditions: 175B
- Use in training: Hide distributed-optimizer communication behind compute.

