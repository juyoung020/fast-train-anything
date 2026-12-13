# Compute attention and MLP in parallel (same input) instead of serially to widen kernel/communication fusion opportunities (`parallel-transformer-block`)

- Category: `kernel-fusion`
- Bottleneck: `communication`, `compute-bound`, `launch-overhead`
- Repositories: 2

Also known as: Attention and MLP in parallel (same input) instead of in series -> fuse the input matmul / Compute attention and MLP in parallel (same input) instead of in series to widen room for kernel and communication fusion

## Cases

### [ref/bytedance](../../analyses/ref__bytedance.md)

- Evidence: [https://arxiv.org/abs/2402.15627 · Parallel transformer block](https://arxiv.org/abs/2402.15627)
- Effect: claim: MFU 47.7% -> 52.3%; source: https://arxiv.org/abs/2402.15627; conditions: 175B, 256-GPU ablation
- Use in training: Choose at the pretraining design stage.
- Pitfalls: A model-structure change - quality must be checked

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://arxiv.org/abs/2204.02311 · Section 2 Parallel Layers](https://arxiv.org/abs/2204.02311)
- Effect: claim: roughly 15% faster training speed at large scales; source: https://arxiv.org/abs/2204.02311; conditions: Small models lose a little quality
- Use in training: Architecture-level fusion

