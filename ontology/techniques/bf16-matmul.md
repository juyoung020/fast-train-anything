# bfloat16 Dense layers on A100 and newer GPUs (`bf16-matmul`)

- Category: `low-precision-training`
- Bottleneck: `compute-bound`, `tensor-core-underuse`
- Repositories: 1

Also known as: bfloat16 Dense layers on A100 and later GPUs

## Cases

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- Evidence: [docs/gpu_performance_tips.md · Matmul precision](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/gpu_performance_tips.md)
- Use in training: Policy/value net matmuls in bf16, sim state kept in fp32.

