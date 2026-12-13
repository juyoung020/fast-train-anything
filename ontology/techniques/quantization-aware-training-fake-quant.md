# QAT: fake-quantize weights (per group) and activations (per token) during training with straight-through gradients so deployment matches the integer model (`quantization-aware-training-fake-quant`)

- Category: `quantization`
- Bottleneck: `correctness-risk`
- Repositories: 2

Also known as: Pass the original value through during quant_delay_steps and switch to the quantized value afterward (delayed quantization) / QAT - fake-quantize (quantize -> dequantize) weights (per group) and activations (per token) during training and pass gradients straight through so numerics match the integer model at deployment

## Cases

### [Xilinx/brevitas](../../analyses/Xilinx__brevitas.md)

- Evidence: [src/brevitas/core/quant/delay.py · _DelayQuant.forward](https://github.com/Xilinx/brevitas/blob/47d3b31ccdc23d6e0af8c6ddb31efd3abb5b9344/src/brevitas/core/quant/delay.py)
- Use in training: A QAT schedule that converges first with floating-point training and then turns quantization on
- Pitfalls: If the counter is not saved in the state_dict, the delay restarts on resume - check _load_from_state_dict handling

```
if self.quant_delay_steps > 0:
    self.quant_delay_steps = self.quant_delay_steps - 1
    return x          # not quantized yet
else:
    return y
```

### [pytorch/ao](../../analyses/pytorch__ao.md)

- Evidence: [torchao/quantization/qat/utils.py · _fake_quantize_per_channel_group / _fake_quantize_per_token](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/quantization/qat/utils.py), [torchao/quantization/qat/fake_quantizer.py · FakeQuantizer](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/quantization/qat/fake_quantizer.py)
- Use in training: For policies to be deployed at low bit width, turn on QAT in the final training phase to absorb PTQ accuracy loss through training
- Pitfalls: The fake-quantization settings at training (group size, symmetry) must match the deployment kernel exactly

