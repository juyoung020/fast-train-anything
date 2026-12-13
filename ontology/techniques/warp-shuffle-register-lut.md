# Keep a 16-entry dequant table in per-lane registers and look up via __shfl_sync (`warp-shuffle-register-lut`)

- Category: `registers-occupancy`
- Bottleneck: `cache-miss`, `memory-bandwidth`
- Repositories: 1

Also known as: Keep the 16-entry dequantization table in per-lane registers and look up via __shfl_sync

## Cases

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- Evidence: [csrc/gemm_4bit_sm80.cu · gemm_4bit_sm80_m16n8k16 (dequant_byte)](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/gemm_4bit_sm80.cu)
- Use in training: Read small lookup tables (codebooks, activation approximations) via warp shuffle instead of shared memory to eliminate bank conflicts and L1 contention
- Pitfalls: Multiply centroid x scale in fp32, then round to bf16 once (avoids double rounding)

```
const float my_lut_f32 = (lane_id < 16) ? lut[lane_id] : 0.0f;
const float hi = __shfl_sync(0xffffffff, my_lut_f32, byte >> 4);
const float lo = __shfl_sync(0xffffffff, my_lut_f32, byte & 0x0f);
const auto dq = make_vec2<T>(hi * scale_f, lo * scale_f);
```

