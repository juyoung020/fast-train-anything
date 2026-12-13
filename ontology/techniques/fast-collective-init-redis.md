# NCCL group init via Redis instead of TCPStore and reordered group creation cut barriers from O(n²) to O(n) (`fast-collective-init-redis`)

- Category: `launch-sync`
- Bottleneck: `developer-time`, `host-sync`
- Repositories: 1

Also known as: NCCL communication-group initialization changed from TCPStore to Redis with a changed group-creation order, barrier O(n^2) -> O(n)

## Cases

### [ref/bytedance](../../analyses/ref__bytedance.md)

- Evidence: [https://arxiv.org/abs/2402.15627 · Fast initialization](https://arxiv.org/abs/2402.15627)
- Effect: claim: 2,048 GPUs 1047s -> under 5s, 10k+ GPUs under 30s; source: https://arxiv.org/abs/2402.15627; conditions: ''
- Use in training: Removes initialization cost under frequent restarts.

