# GSPMD: compiler infers partitioning of all ops from a few tensor sharding annotations (`annotation-driven-spmd-partitioning`)

- Category: `multi-device`
- Bottleneck: `communication`, `developer-time`
- Repositories: 1

Also known as: GSPMD: the compiler infers the partitioning of all operations from a few tensor-sharding annotations

## Cases

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://arxiv.org/abs/2105.04663 · abstract](https://arxiv.org/abs/2105.04663)
- Effect: claim: 50% to 62% compute utilization on up to 2048 TPUv3 cores, up to 1T params; source: https://arxiv.org/abs/2105.04663; conditions: paper
- Use in training: Scale single-device code by just adding annotations

