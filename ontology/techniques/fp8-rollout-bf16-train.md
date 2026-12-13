# Train in BF16; rollouts use weights block-FP8 quantized at every policy update (`fp8-rollout-bf16-train`)

- Category: `low-precision-training`
- Bottleneck: `memory-bandwidth`, `tail-latency`
- Repositories: 1

Also known as: Train in BF16, with rollouts using weights block-FP8-quantized at every policy update

## Cases

### [ref/zhipu](../../analyses/ref__zhipu.md)

- Evidence: [https://arxiv.org/abs/2508.06471 · slime mixed precision](https://arxiv.org/abs/2508.06471)
- Use in training: Raise rollout throughput.
- Pitfalls: Training-inference probability mismatch grows - IS correction needed

