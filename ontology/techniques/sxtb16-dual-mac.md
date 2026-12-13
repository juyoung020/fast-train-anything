# Expand four int8 to two 16-bit pairs with SXTB16, two MACs per SMLAD (DSP extension) (`sxtb16-dual-mac`)

- Category: `simd-intrinsics`
- Bottleneck: `instruction-throughput`
- Repositories: 1

Also known as: Unpack four int8 values into two 16-bit pairs with SXTB16 and do 2 MACs per SMLAD (DSP extension)

## Cases

### [ARM-software/CMSIS-NN](../../analyses/ARM-software__CMSIS-NN.md)

- Evidence: [Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c · arm_nn_mat_mult_nt_t_s8](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c)
- Use in training: On MCUs without a vector unit, do int8 dot products as SIMD within 32-bit registers
- Pitfalls: 2x2 output block (res00..res11) for load reuse - on M cores with ~13 registers, going larger spills

```
val1 = arm_nn_read_s8x4_ia((const int8_t **)&rhs_ptr);
val2 = SXTB16(val1);            // even bytes -> two 16-bit
val1 = SXTB16_RORn(val1, 8);    // odd bytes
res00 = SMLAD(val3, val2, res00);   // 2 MAC
res00 = SMLAD(val0, val1, res00);
```

