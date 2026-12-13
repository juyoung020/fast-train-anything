# Only LoRA params and grads in FP32; GEMM inputs BF16 with FP32 outputs only (no full FP32 activation copies) (`fp32-lora-grad-bf16-gemm`)

- Category: `low-precision-training`
- Bottleneck: `memory-capacity`, `numerical-drift`
- Repositories: 1

Also known as: Only LoRA parameters and gradients in FP32; GEMM inputs BF16 with FP32 outputs only (no full FP32 activation copy)

## Cases

### [axolotl-ai-cloud/axolotl](../../analyses/axolotl-ai-cloud__axolotl.md)

- Evidence: [docs/lora_optims.qmd · FP32 LoRA gradients (lora_fp32_gradients)](https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/docs/lora_optims.qmd)
- Use in training: Reduce bf16 rounding error over long accumulation while only growing memory by the small adapter size
- Pitfalls: Low-rank intermediates and activation derivatives use compute dtype, so fused/unfused are not bitwise identical
- Pitfalls: FSDP2 needs reduce_dtype float32 and DeepSpeed grad_accum_dtype fp32

