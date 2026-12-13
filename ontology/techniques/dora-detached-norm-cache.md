# Detach DoRA weight column norms from the gradient graph and cache them (`dora-detached-norm-cache`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`, `compute-bound`
- Repositories: 1

Also known as: Detach DoRA weight column norm from the gradient graph and cache it

## Cases

### [huggingface/peft](../../analyses/huggingface__peft.md)

- Evidence: [src/peft/tuners/lora/dora.py · DoraLinearLayer.forward](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/dora.py), [src/peft/tuners/lora/dora.py · cache_decorator](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/dora.py)
- Use in training: Treat the norm as a constant in magnitude/direction-decomposed adapters to cut backward cost and memory (DoRA paper sec. 4.3)
- Pitfalls: lora_B.weight @ lora_A.weight errors under FSDP → pass an identity matrix through the module to get the weight product
- Pitfalls: To reuse base_result, bias must be subtracted and re-added

```
weight_norm = weight_norm.detach()
mag_norm_scale = (magnitude / weight_norm).view(1, -1)
lora_result = lora_B(lora_A(x))
result_dora = (mag_norm_scale - 1) * base_result + mag_norm_scale * lora_result * scaling
```

