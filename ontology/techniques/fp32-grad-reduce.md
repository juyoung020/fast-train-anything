# Gradient accumulation across micro-batches and FSDP reduce-scatter in FP32 (`fp32-grad-reduce`)

- Category: `precision`
- Bottleneck: `numerical-drift`
- Repositories: 1

Also known as: Gradient accumulation across microbatches and the FSDP reduce-scatter in FP32

## Cases

### [ref/meta](../../analyses/ref__meta-llama3-llama4-pytorch-blogs.md)

- Evidence: [https://arxiv.org/abs/2407.21783 · 3.3.2 Numerical stability](https://arxiv.org/abs/2407.21783)
- Use in training: Prevent bf16 accumulation error in large-scale DP.

