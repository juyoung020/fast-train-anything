# Merge adapters into base weights before inference: zero extra latency (`merge-adapter-for-inference`)

- Category: `memory-saving`
- Bottleneck: `latency-bound`, `launch-overhead`
- Repositories: 1

Also known as: Merge adapters into base weights before inference for zero added latency

## Cases

### [huggingface/peft](../../analyses/huggingface__peft.md)

- Evidence: [src/peft/tuners/lora/layer.py · Linear.merge](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/layer.py), [src/peft/tuners/lora/layer.py · Linear.get_delta_weight](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/layer.py)
- Use in training: Run the merged model when using a trained policy for deployment/eval rollouts
- Pitfalls: CPU bf16/fp16 matmul is slow, so upcast to fp32 only during merge and downcast back
- Pitfalls: safe_merge=True merges into a new tensor then checks for NaN — slower but protects base weights
- Pitfalls: 4-bit bases go dequantize→merge→requantize, introducing rounding error

```
cast_to_fp32 = device.type == "cpu" and (dtype == torch.float16 or dtype == torch.bfloat16)
output_tensor = transpose(weight_B @ weight_A, self.fan_in_fan_out)
output_tensor.mul_(self.scaling[adapter])
```

