# In FP8 training, activations saved for backward are FP8 (Linear input after attention is E5M6 (`fp8-activation-cache-bf16-moments`)

- Category: `low-precision-training`
- Bottleneck: `activation-memory`, `optimizer-state-memory`
- Repositories: 1

Also known as: In FP8 training, cache activations for backward in FP8 (the Linear input after attention in E5M6 with power-of-2 scales), Adam moments in BF16, master weights and gradients in FP32; embeddings, output head, gating, normalization and attention keep their original precision

## Cases

### [ref/deepseek](../../analyses/ref__deepseek.md)

- Evidence: [https://arxiv.org/abs/2412.19437 · 3.3 FP8 Training (Low-Precision Storage and Communication)](https://arxiv.org/abs/2412.19437)
- Effect: claim: Relative loss error under 0.25% versus BF16; source: https://arxiv.org/abs/2412.19437; conditions: 16B and 230B validation
- Use in training: A reference table of where to lower precision and where to leave it when adopting FP8.
- Pitfalls: Quantizing activation gradients in 128x128 blocks diverges on a 16B MoE at 300B tokens - use 1x128/128x1 tiles.
- Pitfalls: H800 FP8 accumulation is about 14 bits - about 2% relative error at K=4096, so promotion to FP32 is needed every N_C=128.

