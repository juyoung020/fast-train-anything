# Optimal LoRA LR ≈ 10x full fine-tuning (fit 9.8); transfer across models via calibration-table ratios (transfer_lr) (`lora-lr-scaling-rule`)

- Category: `hyperparameter-optimization`
- Bottleneck: `developer-time`, `sample-efficiency`
- Repositories: 1

Also known as: Optimal LoRA LR ~ 10x full fine-tuning (fitted value 9.8), transferred between models by the ratio in a calibration table (transfer_lr)

## Cases

### [thinking-machines-lab/tinker-cookbook](../../analyses/thinking-machines-lab__tinker-cookbook.md)

- Evidence: [tinker_cookbook/hyperparam_utils.py · get_lora_lr_multiplier / transfer_lr](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/hyperparam_utils.py), [https://thinkingmachines.ai/blog/lora/ · LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- Effect: claim: RL with rank-1 LoRA matches full fine-tuning; LoRA FLOPs ~ 2/3 of full; source: https://thinkingmachines.ai/blog/lora/; conditions: Llama-3.1-8B, etc.
- Use in training: Reduce LR sweeps and use very low rank for RL fine-tuning.
- Pitfalls: LoRA on attention only is worse than on MLP only - apply to all layers
- Pitfalls: The LoRA gap grows at large batch

