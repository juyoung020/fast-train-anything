# Pack 4 bytes in one uint32 and unpack nibbles with mask (0x0F0F0F0F) and shifts (`swar-register-level-dequant`)

- Category: `quantization`
- Bottleneck: `instruction-throughput`
- Repositories: 1

Also known as: Hold 4 bytes in one uint32, expand nibbles with a mask (0x0F0F0F0F) and shift, then apply scale to all 4 bytes with one scalar integer multiply and zero point with __vadd4 (SIMD within a register)

## Cases

### [mit-han-lab/omniserve](../../analyses/mit-han-lab__omniserve.md)

- Evidence: [kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu · share_to_reg_one_stage_B](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu)
- Use in training: Process several small integers simultaneously in one register to cut integer conversion and multiply instructions to 1/4
- Pitfalls: If nibble x scale exceeds a byte, the carry spills into the neighboring byte - guaranteed range from two-stage quantization is a precondition
- Pitfalls: Weight order must be pre-rearranged to match compute order (compute-aware reordering)

```
uint32_t loaded_0 = loaded.x & 0x0F0F0F0F;
uint32_t loaded_4 = (loaded.x & 0xF0F0F0F0) >> 4;
uint32_t scale_0 = packed_scales & 0xFF;
uint32_t zero_point_0 = __byte_perm(packed_zeros, 0, 0x00000000);
uint32_t ptr_0 = loaded_0 * scale_0;      // multiply 4 bytes at once (assumes no carry)
ptr[0] = __vadd4(ptr_0, zero_point_0);
```

