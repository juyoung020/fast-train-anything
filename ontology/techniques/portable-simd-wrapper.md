# 태그(d) 로 레인 타입·개수를 표현하는 이식 SIMD 연산 집합(Load/MulAdd/FirstN …), 길이 무관 설계로 SVE/RVV 도 같은 코드 (`portable-simd-wrapper`)

- 분류: `simd-intrinsics`
- 병목: `developer-time`, `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 6개

다른 이름: ARM NEON float32x4 Adam(vfmaq_f32·vsqrtq_f32·vdivq_f32), fp16은 vcvt_f32_f16로 로드 시 변환, TILE마다 OpenMP, 꼬리는 스칼라 / SIMD_LOAD/FMA/SQRT 매크로를 AVX512·AVX256·NEON별로 정의하고 span(1/4/8) 언롤 템플릿 + 꼬리는 좁은 span으로 내려가는 CPU 옵티마이저 / batch<T, A> 값 타입 + requires_arch<A> 태그 디스패치로 ISA 별 커널을 오버로드 해결 시점에 선택, 공통(common) 구현으로 폴백 / 인트린식 단위 에뮬레이션 — simde_mm_add_ps 가 x86 이면 _mm_add_ps, Arm 이면 vaddq_f32, WASM/AltiVec/LSX 동등 명령, 그 외는 벡터 확장 또는 SIMDE_VECTORIZE 스칼라 루프 / 정렬된 고정 길이 Array<Scalar,N> 표현식 템플릿으로 컴파일러 자동 벡터화, 역방향 AD에선 길이 1 / 태그(d) 로 레인 타입·개수를 표현하는 이식 SIMD 연산 집합(Load/MulAdd/FirstN …), 길이 무관 설계로 SVE/RVV 도 같은 코드

## 사례

### [deepspeedai/DeepSpeed](../../analyses/deepspeedai__DeepSpeed.md)

- 근거: [csrc/includes/simd.h · SIMD_FMA / SIMD_WIDTH / ROUND_DOWN](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/includes/simd.h), [csrc/includes/cpu_adam.h · Adam_Optimizer::Step_AVX<span> / Step_SVE / Step_RVV](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/includes/cpu_adam.h), [csrc/adam/cpu_adam_impl.cpp · Step_8 → Step_4 → Step_1](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/adam/cpu_adam_impl.cpp)
- 학습에 쓰는 법: 옵티마이저를 CPU로 오프로드할 때 AVX512/NEON 융합 Adam이어야 GPU 계산과 시간이 맞는다.
- 함정: TILE=128M 원소 타일로 OpenMP 병렬 구간을 나눈다.
- 함정: BF16 변환은 정수 시프트·반올림 바이어스(0x7fff+lsb)·NaN 마스크로 직접 구현.

```
new_rounded_size = ROUND_DOWN(_param_size, SIMD_WIDTH * span);
for (size_t t = 0; t < new_rounded_size; t += TILE) {
#pragma omp parallel for if (parallel)
  for (size_t i = t; i < offset; i += SIMD_WIDTH * span) {
    simd_load<span>(grad_4, grads + i);
    simd_fma<span>(momentum_4, grad_4, betta1_minus1_4, momentum_4);
    simd_sqrt<span>(grad_4, variance_4);
```

### [google/highway](../../analyses/google__highway.md)

- 근거: [g3doc/quick_reference.md · 연산 목록](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/g3doc/quick_reference.md), [g3doc/design_philosophy.md · 설계 원칙](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/g3doc/design_philosophy.md)
- 학습에 쓰는 법: CPU 경로 커널을 ISA 마다 따로 쓰지 않고 한 번만 써서 NEON(그래비톤/애플)·x86 서버 모두에서 사용
- 함정: Lanes(d) 는 SVE/RVV 에서 실행 시 값 — 컴파일 상수로 가정 금지

### [hpcaitech/ColossalAI](../../analyses/hpcaitech__ColossalAI.md)

- 근거: [extensions/csrc/kernel/arm/cpu_adam_arm.cpp · AdamOptimizer::Step_1](https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/extensions/csrc/kernel/arm/cpu_adam_arm.cpp), [extensions/csrc/kernel/arm/cpu_adam_arm.h · simd_load_offset / simd_store_offset](https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/extensions/csrc/kernel/arm/cpu_adam_arm.h)
- 학습에 쓰는 법: ARM 보드(Pi·Jetson CPU)에서 옵티마이저·후처리 원소별 루프의 NEON 템플릿.
- 함정: bf16 경로는 주석 처리(미지원).
- 함정: span 언롤이 없어 DeepSpeed 대비 ILP 낮음(추정).

```
momentum_4 = vmulq_f32(momentum_4, betta1_4);
momentum_4 = vfmaq_f32(momentum_4, grad_4, betta1_minus1_4);
variance_4 = vfmaq_f32(variance_4, grad_4, betta2_minus1_4);
grad_4 = vsqrtq_f32(variance_4);
grad_4 = vfmaq_f32(eps_4, grad_4, bias2_sqrt);
grad_4 = vdivq_f32(momentum_4, grad_4);
```

### [simd-everywhere/simde](../../analyses/simd-everywhere__simde.md)

- 근거: [simde/x86/sse.h · simde_mm_add_ps](https://github.com/simd-everywhere/simde/blob/761ea13f05fb401b0ebb2c5a216b56e12de2cac1/simde/x86/sse.h)
- 학습에 쓰는 법: x86 전용 SIMD 로 짜인 전처리·시뮬 코드를 Arm 학습 노드로 옮길 때 먼저 그대로 빌드하고, 프로파일 상위 함수만 NEON 네이티브로 교체
- 함정: 1:1 대응이 없는 명령(_mm_movemask_epi8, 셔플 등) 은 Arm 에서 여러 명령으로 풀려 느림 — README 도 핫스팟은 점진적으로 네이티브 인트린식으로 옮기라고 권함
- 함정: SIMDE_ENABLE_NATIVE_ALIASES 로 _mm_* 이름을 그대로 쓰면 네이티브 헤더와 함께 include 시 충돌
- 함정: 폴백 루프는 -O2 이상 + 자동 벡터화가 켜져야 빠름(README)

```
#if defined(SIMDE_X86_SSE_NATIVE)
  return _mm_add_ps(a, b);
#else ...
  #if defined(SIMDE_ARM_NEON_A32V7_NATIVE)
    r_.neon_f32 = vaddq_f32(a_.neon_f32, b_.neon_f32);
  #elif defined(SIMDE_VECTOR_SUBSCRIPT_OPS)
    r_.f32 = a_.f32 + b_.f32;
  #else
    SIMDE_VECTORIZE for (...) r_.f32[i] = a_.f32[i] + b_.f32[i];
```

### [su2code/SU2](../../analyses/su2code__SU2.md)

- 근거: [Common/include/parallelization/vectorization.hpp · Array / preferredLen](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/parallelization/vectorization.hpp)
- 학습에 쓰는 법: CPU 환경 스텝을 여러 개체 묶음 SIMD 타입으로 쓰면 같은 코드로 스칼라·벡터 빌드를 오갈 수 있다
- 함정: 역방향 AD에서 SIMD 폭을 키우면 사전 누적(pre-accumulation) 시간이 늘어 이득 없음

```
#ifdef CODI_REVERSE_TYPE
  /*--- Use a SIMD size of 1 for reverse AD, larger sizes increase
   * the pre-accumulation time with no performance benefit. ---*/
  return 1;
#else
  return PREFERRED_SIZE / sizeof(passivedouble);
```

### [xtensor-stack/xsimd](../../analyses/xtensor-stack__xsimd.md)

- 근거: [include/xsimd/arch/xsimd_neon.hpp · broadcast(T val, requires_arch<neon>)](https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/include/xsimd/arch/xsimd_neon.hpp), [include/xsimd/arch/xsimd_common.hpp · common 폴백](https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/include/xsimd/arch/xsimd_common.hpp)
- 학습에 쓰는 법: 학습 데이터 증강·관측 전처리 C++ 확장을 타입 하나로 써서 x86 서버·Arm 노드 공용
- 함정: 아키텍처 상속 체인(neon64 → neon → common) 순서로 해결되므로 상위 ISA 에서 구현이 빠지면 조용히 느린 common 경로로 떨어짐

```
XSIMD_INLINE batch<T, A> broadcast(T val, requires_arch<neon>) noexcept
```

