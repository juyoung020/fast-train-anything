# Terminate a rollout early when 3,000 consecutive tokens all exceed probability 0.99 (`repetition-early-truncation`)

- Category: `scheduling-batching`
- Bottleneck: `tail-latency`
- Repositories: 1

Also known as: End a rollout early if 3,000 consecutive tokens all have probability above 0.99

## Cases

### [ref/minimax](../../analyses/ref__minimax.md)

- Evidence: [https://arxiv.org/abs/2506.13585 · early truncation](https://arxiv.org/abs/2506.13585)
- Use in training: Keep rollouts stuck in repetitive loops from hogging the GPU.

