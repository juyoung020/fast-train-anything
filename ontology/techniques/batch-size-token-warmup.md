# Ramp batch size from 16M to 64M tokens over the first 500B tokens (`batch-size-token-warmup`)

- Category: `hyperparameter-optimization`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Increase the batch from 16M to 64M tokens over the first 500B tokens

## Cases

### [ref/zhipu](../../analyses/ref__zhipu.md)

- Evidence: [https://arxiv.org/abs/2508.06471 · batch size warmup](https://arxiv.org/abs/2508.06471)
- Use in training: Together with Muon (update RMS 0.2) pretraining.

