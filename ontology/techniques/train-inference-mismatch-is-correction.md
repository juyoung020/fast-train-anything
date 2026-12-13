# Correct rollout-engine vs training-engine log-prob mismatch with truncated or masked importance ratios (TIS/MIS) (`train-inference-mismatch-is-correction`)

- Category: `training-loop`
- Bottleneck: `correctness-risk`, `numerical-drift`
- Repositories: 1

Also known as: Correct log-prob mismatch between rollout and training engines with truncated/masked importance ratios (TIS/MIS)

## Cases

### [huggingface/trl](../../analyses/huggingface__trl.md)

- Evidence: [trl/trainer/grpo_trainer.py · vllm_importance_sampling_mode (token_truncate, token_mask, sequence_truncate, sequence_mask)](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/grpo_trainer.py)
- Use in training: Suppress bias even when rollouts run on a fast engine (quantized, different kernels)
- Pitfalls: Fast inference kernels (different precision, not batch-invariant) give different log-probs even with the same weights, effectively off-policy

```
invalid_mis_mask = (raw_vllm_importance_sampling_ratio < min_val) | (raw_vllm_importance_sampling_ratio > max_val)
if self.vllm_importance_sampling_mode in ["sequence_truncate", "token_truncate"]:
    vllm_importance_sampling_ratio = torch.clamp(raw_..., min=clip_min, max=clip_max)
elif self.vllm_importance_sampling_mode in ["sequence_mask", "token_mask"]:
    vllm_importance_sampling_ratio = raw_....masked_fill(invalid_mis_mask, value=0.0)
```

