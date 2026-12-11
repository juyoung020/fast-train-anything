# 타일·스테이지·MMA 모양·스위즐 여부를 comptime 매개변수로 두고 assert 로 레이아웃(레지스터 주소공간·정적 stride) 검증 (`compile-time-dims`)

- 분류: `registers-occupancy`
- 병목: `branch-divergence`, `correctness-risk`, `instruction-throughput`, `memory-roundtrip`, `register-pressure`
- 사용 저장소: 11개

다른 이름: (dtype, 인덱스형, 정렬 여부, maxtopk, 스레드 수, occupancy, B, B2, TMA 단계) 조합마다 인스턴스 파일 생성, __launch_bounds__ 에 목표 occupancy / CRTP + 컴파일 시점 차원·미분 차수 템플릿 인자, if constexpr 로 분기 제거 / DIM 을 컴파일 상수로 박아 상태를 레지스터 상주 / 변수 수·노드 수를 StaticInt/Val 로 컴파일 상수화 / 블록 크기 템플릿 인자 + __launch_bounds__ / 엔진 수·경로 수·흐름 수를 constexpr + static_assert(2의 거듭제곱)로 고정 / 요소 종류를 템플릿 인자로(if constexpr) / 차원·변수 수·정밀도를 템플릿 상수로 박아 완전 언롤 / 타일 크기 전부 템플릿 상수 + __launch_bounds__ / 타일 크기·단계 수·그룹 크기를 템플릿 상수로 하고 쓸모 있는 조합만 인스턴스화 / 타일·스테이지·MMA 모양·스위즐 여부를 comptime 매개변수로 두고 assert 로 레이아웃(레지스터 주소공간·정적 stride) 검증

## 사례

### [DLR-AMR/t8code](../../analyses/DLR-AMR__t8code.md)

- 근거: [src/t8_schemes/t8_standalone/t8_standalone_implementation.hxx · template <t8_eclass TEclass> struct t8_standalone_scheme](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_schemes/t8_standalone/t8_standalone_implementation.hxx)
- 학습에 쓰는 법: 개체 종류별 분기를 템플릿 특수화로 없애 내부 루프를 상수화

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- 근거: [gradsolve/cuda/kernels/tsit5_template.cu.in · #define DIM @D@](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/kernels/tsit5_template.cu.in), [gradsolve/dispatch.py · NVAR_CEILING = 64, DECISION_MAP](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/dispatch.py)
- 학습에 쓰는 법: 환경 상태 차원을 템플릿 상수로 넣어 레지스터에 두고 스필을 kernel-attribute 로 확인한다.
- 함정: dim ≤ 64 만 융합 커널로 라우팅(스필 없음), 그 이상은 다른 엔진

```
// One trajectory, register/stack-resident state (DIM a compile-time literal so ptxas keeps
real y[DIM], k1[DIM], k2[DIM], k3[DIM], k4[DIM], k5[DIM], k6[DIM], k7[DIM], s[DIM], y5[DIM];
```

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- 근거: [marlin/marlin_cuda_kernel.cu · CALL_IF / marlin_cuda](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu)
- 학습에 쓰는 법: 커널 설정을 템플릿으로 고정하고 실제 쓰는 모양만 빌드해 컴파일 시간과 레지스터를 같이 잡는다
- 함정: #pragma unroll 로 Vec<T,n> 인덱스가 모두 컴파일 상수여야 레지스터에 남음(아니면 로컬 메모리로 스필)

```
// For compilation speed, we only define the kernel configurations that have seemed useful
CALL_IF(1,  8,  8, -1)
CALL_IF(1, 16,  4, -1)
CALL_IF(4, 16,  4,  8)
```

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- 근거: [include/cppoptlib/function_base.h · FunctionCRTP](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/function_base.h), [include/cppoptlib/function_expressions.h · FunctionExpr](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/function_expressions.h)
- 학습에 쓰는 법: 작은 고정 크기 문제는 차원을 컴파일 상수로 줘 Eigen 고정 크기 행렬(스택·언롤)을 쓰게 한다.

```
class My3D : public cppoptlib::function::FunctionCRTP<
    My3D, double, cppoptlib::function::DifferentiabilityMode::Second, 3> { ... };
```

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- 근거: [pyfr/backends/base/makoutil.py · array, dot](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/base/makoutil.py)
- 학습에 쓰는 법: 관측 차원·에이전트 수를 상수로 넣어 루프를 풀고 레지스터에 상주

### [deepseek-ai/DeepSelect](../../analyses/deepseek-ai__DeepSelect.md)

- 근거: [csrc/cuda_kernels/v3/instantiations · value_bf16_..._maxtopk_512_numthreads_256_occupancy_2_b_4096_b2_4096_tma_4.cu](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3/instantiations)
- 학습에 쓰는 법: 형태별 특화 인스턴스로 레지스터·공유메모리 예산을 고정.

### [modular/modular](../../analyses/modular__modular.md)

- 근거: [max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo · multistage_mma / _pack_c_frags_as_a_frags](https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo)
- 학습에 쓰는 법: 커널 레지스터 상주 가정을 컴파일 시간 assert 로 박아 리팩터링 중 스필 회귀를 막는다

```
comptime assert src.address_space == .local, "src must be in registers"
comptime assert dst.dtype.is_half_float() and src.dtype == .float32
comptime assert dst.static_stride[1] == 1 and src.static_stride[1] == 1
```

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- 근거: [vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh · template<i32 X, i32 Y, i32 Z> __launch_bounds__(X*Y*Z)](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh)
- 학습에 쓰는 법: 커널 블록 크기를 컴파일 상수로 두면 레지스터 할당을 컴파일러가 맞춘다.

### [siboehm/SGEMM_CUDA](../../analyses/siboehm__SGEMM_CUDA.md)

- 근거: [src/kernels/10_kernel_warptiling.cuh · sgemmWarptiling template](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/10_kernel_warptiling.cuh)
- 학습에 쓰는 법: 개체 상태 크기·스텝 수를 템플릿 상수로 박아 레지스터 배열이 되게 한다
- 함정: 상수가 아니면 threadResults 배열이 로컬메모리로 스필됨

```
template <const int BM, const int BN, const int BK, const int WM, const int WN,
          const int WNITER, const int TM, const int TN, const int NUM_THREADS>
__global__ void __launch_bounds__(NUM_THREADS) sgemmWarptiling(...)
```

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [src/solvers/dg.jl · StaticInt(nnodes(dg))](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dg.jl), [src/solvers/dgsem_structured/dg_3d_turbo.jl · ::Val{NTURBO}, ::Val{NVARS}](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_structured/dg_3d_turbo.jl)
- 학습에 쓰는 법: 상태 차원·스텝 수를 템플릿/상수로 고정해 루프 완전 전개
- 함정: FDSBP 는 노드 수가 런타임 값이라 StaticInt 적용 안 함(타입 불안정)

### [uccl-project/uccl](../../analyses/uccl-project__uccl.md)

- 근거: [collective/efa/transport_config.h · static_assert(is_power_of_two(kMaxPathHistoryPerEngine))](https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/collective/efa/transport_config.h)
- 학습에 쓰는 법: 링 버퍼 크기 등을 2의 거듭제곱 상수로 두어 나머지 연산을 마스크로

