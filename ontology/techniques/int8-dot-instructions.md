# AVX2/AVX-512: vpmaddubsw (u8xs8->s16 pair sum) + vpmaddwd (x1 widen to s32) + vpaddd (`int8-dot-instructions`)

- Category: `quantization`
- Bottleneck: `compute-bound`, `instruction-throughput`
- Repositories: 3

Also known as: 4-bit weight x int8 activation products via sdot (4-element dot->int32) and smmla (I8MM 2x8x2); kernel names encode mr x nr x kr x sr and ISA / AVX2/AVX-512 - vpmaddubsw (u8×s8 -> s16 pair sums) + vpmaddwd (×1 widens to s32) + vpaddd, with VNNI a single vpdpbusd instruction / Dot product (vdot, __ARM_FEATURE_DOTPROD) and INT8 matmul (i8mm, __ARM_FEATURE_MATMUL_INT8) intrinsics

## Cases

### [ARM-software/acle](../../analyses/ARM-software__acle.md)

- Evidence: [main/acle.md · Availability of Dot Product intrinsics / Availability of Armv8.6-A Integer Matrix Multiply intrinsics](https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/main/acle.md), [tools/intrinsic_db/advsimd.csv · vdotq / vmmlaq](https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/tools/intrinsic_db/advsimd.csv)
- Use in training: INT8 policy inference dot products on edge ARM
- Pitfalls: Optional in Armv8.2-8.5 - always branch on feature macros

### [ARM-software/kleidiai](../../analyses/ARM-software__kleidiai.md)

- Evidence: [kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod.c · neon_dotprod variant](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod.c), [kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm.c · sve_i8mm variant](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm.c)
- Use in training: Use 1xN gemv-style variants for decode (m=1) and 4x/16x variants for prefill
- Pitfalls: kr and sr must match the packing format and differ per variant - use the get_kr/get_sr query API

```
static const size_t kai_mr = 1;
static const size_t kai_nr = 8;
static const size_t kai_kr = 16;
static const size_t kai_sr = 2;
```

### [pytorch/FBGEMM](../../analyses/pytorch__FBGEMM.md)

- Evidence: [src/GenerateKernelU8S8S32ACC32.cc · genComputeBlock](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/GenerateKernelU8S8S32ACC32.cc), [src/GenerateKernelU8S8S32ACC32Avx512VNNI.cc · vpdpbusd](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/GenerateKernelU8S8S32ACC32Avx512VNNI.cc)
- Use in training: CPU int8 inference policy and evaluation loops
- Pitfalls: vpmaddubsw saturates to s16 - large u8 x s8 pair sums can overflow so ACC16 variants are handled separately

```
a->vpbroadcastd(AReg, x86::dword_ptr(buffer_A, (i * lda) * sizeof(uint8_t)));
a->vpmaddubsw(res1, AReg, BReg);
a->vpmaddwd(res1, oneReg, res1);
a->vpaddd(VecRegT(i * colRegs + j), res1, VecRegT(i * colRegs + j));
...
a->vpdpbusd(VecRegT(i * colRegs + j), AReg, VecRegT(30 - j));   // VNNI
```

