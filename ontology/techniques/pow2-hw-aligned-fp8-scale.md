# Round FP8 scales up to 2^ceil(log2 s) or a device-supported fixed scale set (16^k) so scaling becomes exponent-bit adjustment (`pow2-hw-aligned-fp8-scale`)

- Category: `quantization`
- Bottleneck: `compute-bound`, `numerical-drift`
- Repositories: 1

Also known as: Round FP8 scales up to 2^ceil(log2 s) or a device-supported fixed scale set (16^k etc.), replacing scale multiplies with exponent-bit adjustment

## Cases

### [intel/neural-compressor](../../analyses/intel__neural-compressor.md)

- Evidence: [neural_compressor/torch/algorithms/fp8_quant/_core/scale_methods/round_scales_function.py · ScaleToPow2.calc](https://github.com/intel/neural-compressor/blob/cc9be954feee38da6eb022eeff715755cf3dbe11/neural_compressor/torch/algorithms/fp8_quant/_core/scale_methods/round_scales_function.py), [neural_compressor/torch/algorithms/fp8_quant/_core/scale_methods/round_scales_function.py · ScaleToHwAligned.calc](https://github.com/intel/neural-compressor/blob/cc9be954feee38da6eb022eeff715755cf3dbe11/neural_compressor/torch/algorithms/fp8_quant/_core/scale_methods/round_scales_function.py)
- Use in training: In FP8 training/inference, power-of-two scales make dequantization an exponent add, bit-exact reproducible with less rounding error accumulation (same idea as MX shared exponents)
- Pitfalls: Ceil always leaves headroom so no overflow, but discards up to 2× precision
- Pitfalls: On Gaudi a cguid-only op (calculate_scale_for_cast) does the same on device — not applicable to generic GPUs

```
def calc(self, scale):
    scale_pow2 = torch.exp2(torch.ceil(torch.log2(scale)))
...
# s = 16^ceil(log16(m)) = 2^(ceil(log2(m)/4)*4)
2.0 ** (torch.ceil(torch.log2(scale_pow2) / scale_factor) * scale_factor)
```

