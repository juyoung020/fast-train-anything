# Requantize block scales (absmax) to 8 bits (double quantization) + offset (`double-quant-absmax`)

- Category: `quantization`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: Re-quantize block scales (absmax) to 8-bit (double quantization) + offset

## Cases

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- Evidence: [csrc/gemm_4bit_sm80.cu · gemm_4bit_sm80_m16n8k16 (absmax_8bit, absmax_code, absmax_offset)](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/gemm_4bit_sm80.cu)
- Use in training: Cuts per-parameter scale overhead from 0.5 bits to about 0.127 bits at block size 64 (estimate - QLoRA paper figure)
- Pitfalls: One top-level absmax per 256 blocks — index is blk_idx >> 8

```
// nested_idx_b was pre-fetched above; __ldg keeps the 1KB codebook in read-only L1.
scale_f = __ldg(&absmax_code[nested_idx_b]) * __ldg(&absmax[blk_idx >> 8]) + absmax_offset_f;
```

