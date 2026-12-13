# Two-layer multi-plane fat tree (MPFT) with an independent network plane per GPU-NIC pair: cheaper scaling than three layers (`multi-plane-fat-tree`)

- Category: `multi-device`
- Bottleneck: `network-bandwidth`
- Repositories: 1

Also known as: A two-layer fat-tree (MPFT) with an independent network plane per GPU-NIC pair, scaling at lower cost than three layers

## Cases

### [ref/deepseek](../../analyses/ref__deepseek.md)

- Evidence: [https://arxiv.org/abs/2505.09343 · Multi-Plane Fat-Tree](https://arxiv.org/abs/2505.09343)
- Effect: claim: $4.39k per endpoint vs FT3 $7.5k, up to 16,384 GPUs; source: https://arxiv.org/abs/2505.09343; conditions: theory
- Use in training: A reference for cluster design (not something to implement directly).

