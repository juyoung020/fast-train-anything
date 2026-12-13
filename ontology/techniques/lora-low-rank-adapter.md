# Freeze base weights, train only the low-rank adapter W + (alpha/r)·B·A (`lora-low-rank-adapter`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`, `optimizer-state-memory`
- Repositories: 2

Also known as: Freeze base weights and train only the W + (alpha/r)·B·A low-rank adapter / Inject LoRA/quantization into existing modules via peft interceptors

## Cases

### [google-deepmind/gemma](../../analyses/google-deepmind__gemma.md)

- Evidence: [gemma/peft/_lora.py · LoRA](https://github.com/google-deepmind/gemma/blob/19e2a13999ba10b818ee128dfe33a8d50afa1684/gemma/peft/_lora.py), [gemma/peft/_quantization.py · IntDense int4, SimulateQuantizedDense SFP8](https://github.com/google-deepmind/gemma/blob/19e2a13999ba10b818ee128dfe33a8d50afa1684/gemma/peft/_quantization.py)
- Use in training: Fine-tuning memory savings

### [huggingface/peft](../../analyses/huggingface__peft.md)

- Evidence: [src/peft/tuners/lora/layer.py · Linear.forward](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/layer.py), [src/peft/tuners/lora/layer.py · LoraLayer.update_layer](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/layer.py)
- Use in training: Fine-tuning large policy/value nets with 0.1–1% trainable params, eliminating Adam state and gradient memory
- Pitfalls: B is zero-initialized, so output equals the base model at the start of training
- Pitfalls: Adapters default to higher precision (fp32) than the base — inputs are cast to the adapter dtype

```
scaling = self.scaling[active_adapter]
x = self._cast_input_dtype(x, lora_A.weight.dtype)
result = result + lora_B(lora_A(dropout(x))) * scaling
```

