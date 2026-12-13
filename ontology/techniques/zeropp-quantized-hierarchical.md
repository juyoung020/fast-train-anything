# ZeRO++: block-quantized all-gather, intra-node weight replica remapping (hpZ), all-to-all quantized gradient averaging (`zeropp-quantized-hierarchical`)

- Category: `parallelism-data`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 1

Also known as: ZeRO++ - block-quantized all-gather, remapping (hpZ) that keeps a weight copy within the node, all-to-all-based quantized gradient averaging

## Cases

### [ref/microsoft](../../analyses/ref__microsoft-zeropp-ulysses-domino.md)

- Evidence: [https://arxiv.org/abs/2306.10209 · ZeRO++](https://arxiv.org/abs/2306.10209)
- Effect: claim: 4x less communication, up to 2.16x on 384 GPUs; source: https://arxiv.org/abs/2306.10209; conditions: Low-bandwidth cluster
- Use in training: ZeRO-3 on slow networks and small per-GPU batches.

