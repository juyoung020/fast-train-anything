# NVFP4 pretraining: 16-element block E4M3 scales + FP32 tensor scale (`nvfp4-pretraining-recipe`)

- Category: `low-precision-training`
- Bottleneck: `compute-bound`, `numerical-drift`
- Repositories: 1

Also known as: NVFP4 pretraining - 16-element-block E4M3 scales + FP32 tensor scale, 16x16 2D scales for weights, 16x16 random Hadamard only on Wgrad inputs, stochastic rounding of gradients, ~16% of linear layers (first 2, last 8 blocks) in BF16, switch to BF16 just before decay

## Cases

### [ref/nvidia](../../analyses/ref__nvidia-nvfp4-fp8-megatron-moe.md)

- Evidence: [https://arxiv.org/abs/2509.25149 · NVFP4 recipe](https://arxiv.org/abs/2509.25149)
- Effect: claim: MMLU-Pro 62.58 vs FP8 62.62; switching to BF16 after 8.2T tokens cuts relative loss error 1.5% -> 0.5%; MXFP4 needs 36% more tokens for the same loss; source: https://arxiv.org/html/2509.25149v2; conditions: 12B, 10T tokens
- Use in training: Combination of layer selection, Hadamard and SR in Blackwell FP4 training.
- Pitfalls: High-precision layers are under 15%, mostly at the end

