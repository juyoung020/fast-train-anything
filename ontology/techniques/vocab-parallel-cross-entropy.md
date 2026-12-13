# CE on vocab-sharded TP logits: all-reduce only max, sum and target logit, no full logit gather (`vocab-parallel-cross-entropy`)

- Category: `parallelism-model`
- Bottleneck: `activation-memory`, `communication`
- Repositories: 1

Also known as: Compute CE from logits split along the vocabulary dimension across TP ranks by all-reducing only the max, sum and target logit, without gathering the full logits

## Cases

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- Evidence: [megatron/core/ops/loss/cross_entropy.py · VocabParallelCrossEntropy (calculate_logits_max, exp_logits_inplace)](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/ops/loss/cross_entropy.py)
- Use in training: When splitting a large output layer across GPUs, reduce communication to a few scalars per row.

```
target_mask = (target < vocab_start_index) | (target >= vocab_end_index)
masked_target = target.clone() - vocab_start_index
masked_target[target_mask] = 0
```

