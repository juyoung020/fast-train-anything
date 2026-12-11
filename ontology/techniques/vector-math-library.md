# 초월함수를 SLEEF 벡터 버전(AVX2 4폭/SSE4 2폭)으로 (`vector-math-library`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`
- 사용 저장소: 4개

다른 이름: batch 에 대한 sin/cos/exp/log 등 벡터 초월함수와 Payne-Hanek 범위 축소(rem_pio2) / exp(x)=2^n(1+poly(r)), r 을 ln2 hi/lo 두 항으로 축소, 지수 비트에 정수 n 을 시프트 가산해 스케일 생성 / 다항 근사(FMA Horner) + 비트 조작 지수 재구성으로 sin/exp/log 를 벡터 폭 그대로 계산 / 초월함수를 SLEEF 벡터 버전(AVX2 4폭/SSE4 2폭)으로

## 사례

### [ARM-software/optimized-routines](../../analyses/ARM-software__optimized-routines.md)

- 근거: [math/aarch64/advsimd/la/expf.c · vshlq_n_u32 (..., 23) / exponent_bias](https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/math/aarch64/advsimd/la/expf.c)
- 학습에 쓰는 법: softmax·GAE 할인 계산의 exp 를 벡터판으로

```
uint32x4_t e = vshlq_n_u32 (vreinterpretq_u32_s32 (vcvtq_s32_f32 (n)), 23);
float32x4_t scale = vreinterpretq_f32_u32 (vaddq_u32 (e, d->exponent_bias));
```

### [PsuAeroacoustics/OpenCOPTER](../../analyses/PsuAeroacoustics__OpenCOPTER.md)

- 근거: [source/opencopter/math/trigonometry.d · acos (Sleef_finz_acosd4_u10avx2 / Sleef_cinz_acosd2_u10sse4, static if(use_sleef))](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/math/trigonometry.d), [source/opencopter/math/sleef.d · SLEEF 바인딩](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/math/sleef.d)
- 학습에 쓰는 법: 루프 안 sin/cos/acos 가 벡터화를 막으면 SLEEF 같은 벡터 수학 라이브러리로 교체.
- 함정: 1.0 ULP(u10) 정확도 버전 사용 — 더 빠른 u35 는 정확도 하락

### [shibatch/sleef](../../analyses/shibatch__sleef.md)

- 근거: [src/libm/sleefsimdsp.c · xsinf 다항식 (2.6083e-06, -1.981e-04, 8.333e-03, -0.16667)](https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/sleefsimdsp.c)
- 학습에 쓰는 법: CPU 시뮬의 삼각·지수 함수를 스칼라 libm 대신 SLEEF 벡터판으로

```
u = vcast_vf_f(2.6083159809786593541503e-06f);
u = vmla_vf_vf_vf_vf(u, s, vcast_vf_f(-0.0001981069071916863322258f));
u = vmla_vf_vf_vf_vf(u, s, vcast_vf_f(0.00833307858556509017944336f));
u = vmla_vf_vf_vf_vf(u, s, vcast_vf_f(-0.166666597127914428710938f));
```

### [xtensor-stack/xsimd](../../analyses/xtensor-stack__xsimd.md)

- 근거: [include/xsimd/arch/common/xsimd_common_math.hpp · 공통 수학 함수](https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/include/xsimd/arch/common/xsimd_common_math.hpp), [include/xsimd/math/xsimd_rem_pio2.hpp · rem_pio2](https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/include/xsimd/math/xsimd_rem_pio2.hpp)
- 학습에 쓰는 법: 관측 계산의 삼각함수(각도 특징) 를 벡터화
- 함정: libm 과 ULP 차이 — 결정성 비교 시 같은 구현 사용

