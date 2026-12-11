# 초월함수를 SLEEF 벡터 버전(AVX2 4폭/SSE4 2폭)으로 (`vector-math-library`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PsuAeroacoustics/OpenCOPTER](../../analyses/PsuAeroacoustics__OpenCOPTER.md)

- 근거: [source/opencopter/math/trigonometry.d · acos (Sleef_finz_acosd4_u10avx2 / Sleef_cinz_acosd2_u10sse4, static if(use_sleef))](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/math/trigonometry.d), [source/opencopter/math/sleef.d · SLEEF 바인딩](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/math/sleef.d)
- 학습에 쓰는 법: 루프 안 sin/cos/acos 가 벡터화를 막으면 SLEEF 같은 벡터 수학 라이브러리로 교체.
- 함정: 1.0 ULP(u10) 정확도 버전 사용 — 더 빠른 u35 는 정확도 하락

