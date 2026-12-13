# Apply different adapters per sample within one batch (sub-batch indexing) (`mixed-adapter-batch`)

- Category: `scheduling-batching`
- Bottleneck: `launch-overhead`, `load-imbalance`
- Repositories: 1

## Cases

### [huggingface/peft](../../analyses/huggingface__peft.md)

- Evidence: [src/peft/tuners/lora/layer.py · LoraLayer._mixed_batch_forward](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/layer.py)
- Use in training: Share base compute when evaluating/rolling out multiple policies (adapters) on one base simultaneously
- Pitfalls: Base layer runs once over the full batch, adapters loop per unique adapter — slow with many adapter types

```
result = self.base_layer(x, *args, **kwargs)
for i, active_adapter in enumerate(unique_adapters):
    sub_batch = x[sub_batch_indices_list[i]].to(lora_A.weight.dtype)
    lora_output = lora_B(lora_A(dropout(sub_batch))) * scaling
    result[sub_batch_indices_list[i]] += lora_output.to(torch_result_dtype)
```

