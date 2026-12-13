# Rank-stabilized scaling alpha/sqrt(r) (`rslora-rank-stable-scaling`)

- Category: `optimizer-design`
- Bottleneck: `sample-efficiency`
- Repositories: 1

## Cases

### [huggingface/peft](../../analyses/huggingface__peft.md)

- Evidence: [src/peft/tuners/lora/layer.py · LoraLayer.update_layer (use_rslora)](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/layer.py)
- Use in training: Reduces learning-rate re-search when sweeping ranks
- Pitfalls: With alpha/r, raising rank shrinks update size, so learning rate must be retuned

```
if use_rslora:
    self.scaling[adapter_name] = lora_alpha / math.sqrt(r)
else:
    self.scaling[adapter_name] = lora_alpha / r
```

