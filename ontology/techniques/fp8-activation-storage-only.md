# Compute in BF16, store backward activations only as FP8-E4M3 (1x128 tiles, FP32 scales) + offload remaining activations to CPU (copy engine) (`fp8-activation-storage-only`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`
- Repositories: 1

Also known as: Compute in BF16, store only the activations saved for backward in FP8-E4M3 (1x128 tiles, FP32 scales) + CPU offload of the other activations (copy engine)

## Cases

### [ref/moonshot](../../analyses/ref__moonshot.md)

- Evidence: [https://arxiv.org/abs/2507.20534 · Activation reduction](https://arxiv.org/abs/2507.20534)
- Effect: claim: About 30GB state per GPU, training 1T with model parallelism of 256 GPUs; source: https://arxiv.org/abs/2507.20534; conditions: H800, PP16 (VPP), EP16, ZeRO-1
- Use in training: Shrink PP stages by combining recomputation (LayerNorm, SwiGLU, MLA up-proj) + FP8 storage + offload.
- Pitfalls: FP8 is for storage only - not used in compute, reducing accuracy risk

