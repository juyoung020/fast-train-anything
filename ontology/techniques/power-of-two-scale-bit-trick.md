# FP8 scales as powers of two (UE8M0): ceil log2 via exponent-bit extraction + nonzero mantissa check, 2^n via reinterpreting (n+127)<<23 (`power-of-two-scale-bit-trick`)

- Category: `precision`
- Bottleneck: `instruction-throughput`, `numerical-drift`
- Repositories: 1

Also known as: FP8 scales as powers of two (UE8M0) — log2 ceil via exponent-bit extraction + nonzero-mantissa check; 2^n computed by reinterpreting (n+127)<<23

## Cases

### [deepseek-ai/DeepSeek-V3.2-Exp](../../analyses/deepseek-ai__DeepSeek-V3.2-Exp.md)

- Evidence: [inference/kernel.py · fast_log2_ceil, fast_pow2, fast_round_scale](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/inference/kernel.py)
- Use in training: Power-of-two scales make multiplication an exponent add, so no dequantization error, and compatible with hardware MX formats.

```
bits_x = T.reinterpret("uint32", x)
exp_x = (bits_x >> 23) & 0xFF
man_bits = bits_x & ((1 << 23) - 1)
return T.Cast("int32", exp_x - 127 + T.if_then_else(man_bits != 0, 1, 0))
```

