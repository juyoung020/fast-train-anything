# Gradient reduce in BF16 and parameter gather in FP8 to cut DP traffic (numerical care for ring algorithms at DP≥128, SHARP is safe) (`bf16-grad-reduce`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 1

Also known as: Reduce gradients in BF16 and gather parameters in FP8 to cut DP communication volume (ring algorithm at DP>=128 needs numerical care, SHARP is safe)

## Cases

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- Evidence: [docs/performance-guide.md · Communication Data Types / Performance at Scale](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md)
- Use in training: For bandwidth-bound DP communication, lower precision first.
- Pitfalls: Sequential ring accumulation at large DP may cause BF16 precision problems (docs).

