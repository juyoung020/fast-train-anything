# llamafile_sgemm 진입 시 X86_HAVE(AVX/FMA/AVX2/AVX512F/VNNI/BF16…) 로 판별해 파일별(…_amd_avx2.cpp (`isa-feature-tiered-kernels`)

- 분류: `simd-intrinsics`
- 병목: `developer-time`, `instruction-throughput`
- 사용 저장소: 13개

다른 이름: DYNAMIC_ARCH — 여러 코어용 커널 묶음을 한 라이브러리에 넣고 시작 시 CPUID/MIDR 로 gotoblas 함수 테이블 선택(KERNEL.<코어> 파일로 구성) / SIMD 코들렛(simd-support/simd-avx.h, simd-neon.h) 을 같은 생성기 출력에서 ISA 별 매크로로 만들고 플래너가 지원 ISA 코들렛만 후보에 넣음 / gemm-config 가 hardware_config 의 arch_flags(AVX512AMX-FP16 → AVX512FP16 → SKX → AVX2 → FMA3) 와 코어 uarch 로 커널 표를 채움, big/little 코어마다 다른 커널(XNN_INIT_HMP_GEMM_UKERNEL) / haswell·icelake·westmere·arm64 등 구현을 런타임 CPU 감지로 선택(implementation.cpp) / lib 의 DISPATCH 매크로 + constructor 속성으로 시작 시 CPUID 판별(SPR/ICL/SKX/AVX2), XSS_DISABLE_AVX512 환경변수로 끌 수 있음 / llamafile_sgemm 진입 시 X86_HAVE(AVX/FMA/AVX2/AVX512F/VNNI/BF16…) 로 판별해 파일별(…_amd_avx2.cpp, _zen4.cpp, _arm82.cpp) 컴파일된 함수 선택 / mkrename/mkdisp 로 ISA 별 심볼(_ZGV… 벡터 ABI 이름) 과 디스패처를 생성, 첫 호출 때 CPUID 로 함수 포인터 고정 / xsimd::dispatch<arch_list<avx2, sse2>>(functor) — ISA 별 번역 단위를 해당 플래그로 따로 컴파일하고 실행 시 CPU 가 지원하는 최상위 판을 호출 / 같은 소스를 대상 ISA 마다 재-include 해 여러 번 컴파일(HWY_TARGET_TOGGLE), HWY_DYNAMIC_DISPATCH 로 실행 시 최적 대상 선택 / 같은 함수를 scalar/AVX/AVX2/AVX-512 판으로 두고 CPU 기능 검사 후 선택 / 연산자마다 순수 C·DSP·MVE(·SME) 판을 두고 컴파일/실행 시 ISA 기능으로 선택 / 컴파일 시 매크로(SIMDE_*_NATIVE) 로 가능한 가장 빠른 구현을 선택(런타임 디스패치 아님) / 함수 다중 버전(target_version/target_clones) + __ARM_FEATURE_* 매크로로 기능별 커널 자동 선택

## 사례

### [ARM-software/CMSIS-NN](../../analyses/ARM-software__CMSIS-NN.md)

- 근거: [README.md · Current Operator Support](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/README.md), [Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c · #if defined(ARM_MATH_MVEI) / #elif defined(ARM_MATH_DSP)](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c)
- 학습에 쓰는 법: CPU 커널을 스칼라 기준판 + SIMD 판으로 두고 같은 테스트로 대조
- 함정: 판마다 결과가 비트 동일해야 함 — 세 판 모두 같은 참조로 테스트

```
#if defined(ARM_MATH_MVEI)
    ... vector path
#elif defined(ARM_MATH_DSP)
    ... SMLAD path
#else
    ... pure C
```

### [ARM-software/acle](../../analyses/ARM-software__acle.md)

- 근거: [main/acle.md · Function Multi Versioning: __attribute__((target_version(...))) / target_clones](https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/main/acle.md), [main/design_documents/function-multi-versioning.md · 설계 문서](https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/main/design_documents/function-multi-versioning.md)
- 학습에 쓰는 법: dotprod/i8mm/SVE 유무가 다른 ARM 보드에 한 바이너리로 배포
- 함정: default 판이 반드시 있어야 함

```
int __attribute__((target_version("simd"))) f (int c = 1);
```

### [FFTW/fftw3](../../analyses/FFTW__fftw3.md)

- 근거: [simd-support/simd-avx.h · AVX 매크로](https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/simd-support/simd-avx.h), [simd-support/simd-neon.h · NEON 매크로](https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/simd-support/simd-neon.h)
- 학습에 쓰는 법: 같은 생성 코드를 매크로 계층만 바꿔 여러 ISA 로

### [Mozilla-Ocho/llamafile](../../analyses/Mozilla-Ocho__llamafile.md)

- 근거: [llamafile/sgemm.cpp · X86_HAVE(...) 분기](https://github.com/Mozilla-Ocho/llamafile/blob/389ca81d4bdd5bfe0f2be86dfae3a05cb7606cff/llamafile/sgemm.cpp)
- 학습에 쓰는 법: 단일 바이너리 배포

### [OpenMathLib/OpenBLAS](../../analyses/OpenMathLib__OpenBLAS.md)

- 근거: [driver/others/dynamic.c · gotoblas 테이블 선택](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/driver/others/dynamic.c), [driver/others/dynamic_arm64.c · Arm 코어 판별](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/driver/others/dynamic_arm64.c), [kernel/arm64/KERNEL.NEOVERSEV1 · 코어별 커널 목록](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/kernel/arm64/KERNEL.NEOVERSEV1)
- 학습에 쓰는 법: 컨테이너 이미지 하나로 이기종 클러스터 배포
- 함정: OPENBLAS_CORETYPE 로 강제 가능 — 잘못된 판별 시 느린 커널

### [google/XNNPACK](../../analyses/google__XNNPACK.md)

- 근거: [src/configs/gemm-config.c · xnn_init_hardware_config / XNN_INIT_HMP_GEMM_UKERNEL / xnn_uarch_cortex_a55](https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/configs/gemm-config.c)
- 학습에 쓰는 법: 이기종 코어 SoC 에서 스레드별 커널 선택
- 함정: 스레드가 코어 사이를 옮겨 다니면 잘못된 판 실행 가능 — HMP 는 실행 스레드의 현재 코어 기준

```
// UARCH 0 is big core.  1 is medium or little core.
switch (hardware_config->uarch[XNN_UARCH_INDEX]) {
  case xnn_uarch_cortex_a55:
    f16_gemm_config.minmax.gemm[XNN_MR_TO_INDEX(6)] = XNN_INIT_HMP_GEMM_UKERNEL(xnn_f16_gemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_cortex_a55);
```

### [google/highway](../../analyses/google__highway.md)

- 근거: [g3doc/impl_details.md · per-target include guard (HWY_TARGET_TOGGLE)](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/g3doc/impl_details.md), [hwy/foreach_target.h · foreach_target](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/foreach_target.h)
- 학습에 쓰는 법: 학습 데이터 전처리·CPU 시뮬 핫루프를 한 바이너리로 배포하되 실행 장비의 최고 ISA(AVX-512/SVE) 를 자동 사용
- 함정: README: 컴파일러가 대상 밖 명령을 고르면 runtime dispatch 에서 SIGILL — 대상별 속성 영역(HWY_BEFORE_NAMESPACE) 밖에서 SIMD 코드 쓰지 말 것
- 함정: AVX-512 다운클럭: sort README 는 Skylake-X 단일 코어에서는 영향이 작다고 측정

```
#if defined(HWY_PATH_NAME_INL_H_) == defined(HWY_TARGET_TOGGLE)
// contents to include once per target
```

### [intel/optimization-manual](../../analyses/intel__optimization-manual.md)

- 근거: [chap18/ex10/avx512_compress.c · scalar_compress / avx_compress / avx2_compress / avx512_compress](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap18/ex10/avx512_compress.c), [chap5/ex15/supports_avx2.s · supports_avx2 (cpuid)](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap5/ex15/supports_avx2.s)
- 학습에 쓰는 법: 배포 대상 CPU가 섞여 있을 때 시뮬 SIMD 커널을 기능별로 분기
- 함정: 테스트는 실행 CPU에 없는 명령이면 건너뜀 — CI CPU 기종이 검증 범위를 정함

### [intel/x86-simd-sort](../../analyses/intel__x86-simd-sort.md)

- 근거: [lib/x86simdsort.cpp · DISPATCH / XSS_ATTRIBUTE_CONSTRUCTOR / XSS_DISABLE_AVX512](https://github.com/intel/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/lib/x86simdsort.cpp)
- 학습에 쓰는 법: 배포 바이너리 하나

### [shibatch/sleef](../../analyses/shibatch__sleef.md)

- 근거: [src/libm/mkdisp.c · 디스패처 생성기](https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/mkdisp.c), [src/libm/dispavx.c.org · AVX 디스패치 템플릿](https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/dispavx.c.org)
- 학습에 쓰는 법: 컴파일러 자동 벡터화(OpenMP declare simd) 가 SLEEF 벡터 ABI 이름을 직접 호출하게 할 수 있음

### [simd-everywhere/simde](../../analyses/simd-everywhere__simde.md)

- 근거: [simde/simde-features.h · SIMDE_X86_SSE_NATIVE / SIMDE_ARM_NEON_A32V7_NATIVE](https://github.com/simd-everywhere/simde/blob/761ea13f05fb401b0ebb2c5a216b56e12de2cac1/simde/simde-features.h)
- 학습에 쓰는 법: 대상 장비 -march 를 명시해 빌드
- 함정: 실행 장비 기능이 아니라 컴파일 플래그 기준 — -march 를 낮게 잡으면 폴백 경로로 빌드됨

### [simdjson/simdjson](../../analyses/simdjson__simdjson.md)

- 근거: [src/implementation.cpp · 구현 선택](https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/src/implementation.cpp)
- 학습에 쓰는 법: 배포 바이너리 하나

### [xtensor-stack/xsimd](../../analyses/xtensor-stack__xsimd.md)

- 근거: [docs/source/api/dispatching.rst · xsimd::dispatch](https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/docs/source/api/dispatching.rst), [test/doc/explicit_use_of_an_instruction_set_mean_tag_dispatch.cpp · 태그 디스패치 예제](https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/test/doc/explicit_use_of_an_instruction_set_mean_tag_dispatch.cpp)
- 학습에 쓰는 법: 배포 바이너리 하나로 클러스터 노드별 최고 ISA 사용
- 함정: 각 ISA 판은 별도 cpp 에서 그 ISA 플래그로 컴파일해야 함(헤더만으로는 불가)

```
auto dispatched = xsimd::dispatch<xsimd::arch_list<xsimd::avx2, xsimd::sse2>>(sum{});
float res = dispatched(data, 17);
```

