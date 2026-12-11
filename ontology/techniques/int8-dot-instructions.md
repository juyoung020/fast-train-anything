# 내적(vdot, __ARM_FEATURE_DOTPROD)·INT8 행렬곱(i8mm, __ARM_FEATURE_MATMUL_INT8) 인트린식 (`int8-dot-instructions`)

- 분류: `quantization`
- 병목: `compute-bound`, `instruction-throughput`
- 사용 저장소: 3개

다른 이름: 4비트 가중치 × int8 활성 곱을 sdot(4원소 dot→int32)·smmla(I8MM 2×8×2) 로, 커널 이름에 mr×nr×kr×sr 과 ISA 표기 / AVX2/AVX-512: vpmaddubsw(u8×s8→s16 쌍합) + vpmaddwd(×1 로 s32 확장) + vpaddd, VNNI 는 vpdpbusd 한 명령 / 내적(vdot, __ARM_FEATURE_DOTPROD)·INT8 행렬곱(i8mm, __ARM_FEATURE_MATMUL_INT8) 인트린식

## 사례

### [ARM-software/acle](../../analyses/ARM-software__acle.md)

- 근거: [main/acle.md · Availability of Dot Product intrinsics / Availability of Armv8.6-A Integer Matrix Multiply intrinsics](https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/main/acle.md), [tools/intrinsic_db/advsimd.csv · vdotq / vmmlaq](https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/tools/intrinsic_db/advsimd.csv)
- 학습에 쓰는 법: 엣지 ARM에서 INT8 정책 추론 내적
- 함정: Armv8.2~8.5에선 선택 기능 — 반드시 기능 매크로로 분기

### [ARM-software/kleidiai](../../analyses/ARM-software__kleidiai.md)

- 근거: [kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod.c · neon_dotprod 변형](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp4x8_qsi4cxp4x4_16x4x32_neon_dotprod.c), [kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm.c · sve_i8mm 변형](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp2vsx8sf32_qsi4cxp8x8s16s0sf32bf32_8vsx8_sve_i8mm.c)
- 학습에 쓰는 법: 디코드(m=1) 는 1×N gemv 형 변형, 프리필은 4×/16× 변형으로 나눠 사용
- 함정: kr·sr 은 패킹 형식과 맞춰야 하며 변형마다 다름 — get_kr/get_sr 조회 API 사용

```
static const size_t kai_mr = 1;
static const size_t kai_nr = 8;
static const size_t kai_kr = 16;
static const size_t kai_sr = 2;
```

### [pytorch/FBGEMM](../../analyses/pytorch__FBGEMM.md)

- 근거: [src/GenerateKernelU8S8S32ACC32.cc · genComputeBlock](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/GenerateKernelU8S8S32ACC32.cc), [src/GenerateKernelU8S8S32ACC32Avx512VNNI.cc · vpdpbusd](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/GenerateKernelU8S8S32ACC32Avx512VNNI.cc)
- 학습에 쓰는 법: CPU int8 추론 정책·평가 루프
- 함정: vpmaddubsw 는 s16 포화 — 큰 u8×s8 쌍합이 넘칠 수 있어 ACC16 변형은 별도 처리

```
a->vpbroadcastd(AReg, x86::dword_ptr(buffer_A, (i * lda) * sizeof(uint8_t)));
a->vpmaddubsw(res1, AReg, BReg);
a->vpmaddwd(res1, oneReg, res1);
a->vpaddd(VecRegT(i * colRegs + j), res1, VecRegT(i * colRegs + j));
...
a->vpdpbusd(VecRegT(i * colRegs + j), AReg, VecRegT(30 - j));   // VNNI
```

