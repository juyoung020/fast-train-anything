# Unpack signed int4 pairs with 'shl (`int4-nibble-shift-unpack`)

- Category: `quantization`
- Bottleneck: `instruction-throughput`, `memory-bandwidth`
- Repositories: 1

Also known as: Unpack signed int4 pairs with two instructions, 'shl

## Cases

### [ARM-software/kleidiai](../../analyses/ARM-software__kleidiai.md)

- Evidence: [kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod.c · kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod (inline asm)](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod.c)
- Use in training: For 4-bit quantized policy/LLM inference on CPU, feed nibbles directly into dot products without sign-extension instructions
- Pitfalls: Requires weights prepacked as 'signed nibble + s1s0 order' (rhs_pack_nxk_qsi4cxp_qs4cxs1s0)
- Pitfalls: int32 accumulators grow 16x, so check overflow headroom for very large k (estimate)

```
"movi v5.16b, #0xf0\n"
"shl v24.16b, v0.16b, #0x4\n"
"and v0.16b, v0.16b, v5.16b\n"
".inst 0x4e9c9704  // sdot v4.4s, v24.16b, v28.16b\n"
".inst 0x4e949404  // sdot v4.4s, v0.16b, v20.16b\n"
```

