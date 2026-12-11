# 정밀도 필요한 양(거리·지연·위상차)만 FP64, 나머지 FP32 (`mixed-precision-refinement`)

- 분류: `precision`
- 병목: `fp64-throughput`, `memory-bandwidth`, `numerical-drift`
- 사용 저장소: 4개

다른 이름: 바깥 CG·연산자는 f64, V-cycle 전처리는 f32(연산의 대부분), 내적은 f64 누적 / 선형 시스템 행렬·전처리를 su2mixedfloat(float)로, 외부 해는 double로(USE_MIXED_PRECISION) / 잔차·갱신은 FP64, 행렬·전처리·Krylov 는 FP32(MixedF32) 또는 비대각 FP16(MixedF16) + 반복 개선 / 정밀도 필요한 양(거리·지연·위상차)만 FP64, 나머지 FP32

## 사례

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- 근거: [crates/filasim-core/src/mg.rs · Mg::solve (doc "Mixed-precision MGCG") / precondition (par::demote → v_cycle → par::promote)](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs), [crates/filasim-core/src/par.rs · dot ("Dot product with f64 accumulation")](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/par.rs), [PHASE1_RESULTS.md · The one real bug found 절 (f32 만 쓰면 격자를 세밀하게 할수록 더 뻣뻣해짐, 혼합으로 +20 % 시간에 수렴 복구)](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/PHASE1_RESULTS.md)
- 효과: +20 % 시간으로 교과서적 수렴 복구
- 학습에 쓰는 법: 반복 솔버 내부 대부분은 f32 로, 잔차와 바깥 루프만 f64 로.
- 함정: f32 만 쓰면 K·u 상쇄 잡음이 정확도를 묶어 둔다. 상한은 κ ∝ (L/h)² 로 나빠지고, 세밀화 수렴 단언으로 막아 둠

### [mberto79/XCALibre.jl](../../analyses/mberto79__XCALibre.jl.md)

- 근거: [src/Solve/Solve_1_mixed_precision.jl · MixedF32, MixedF16, _attainable_rtol](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Solve/Solve_1_mixed_precision.jl)
- 학습에 쓰는 법: GPU 시뮬의 내부 선형풀이를 FP32/FP16 저장으로 돌리고 잔차만 FP64 로 확인해 메모리 트래픽을 절반 이하로 줄인다.
- 함정: FP32 한 번은 잔차를 1e-5 이상 못 줄임 → rtol 까지 보정 반복
- 함정: F16 은 단위 대각 대칭 스케일링 필요, 대각은 F32 로 보상. 네이티브 F16 없는 CPU 는 F32 보다 느림

```
_attainable_rtol(::MixedF32) = 1e-5
_attainable_rtol(::MixedF16) = 1e-3
# residual r = b - Ax and update x += d in mesh float type; Krylov/matrix/preconditioner Float32
```

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [benchmarks/precision_ab.py · 모듈 docstring — 템플릿 타입 H(double)/L(float_t)](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/precision_ab.py), [src/radarsimpy/includes/type_def.pxd · ctypedef float float_t](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/src/radarsimpy/includes/type_def.pxd), [CHANGELOG.md · 15.5.0 Changed — mixed-precision math](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md)
- 효과: claim: mesh baseband 약 4배, 점표적·간섭 GPU 1.1–2.6배 CPU 1.05–4.4배; source: CHANGELOG.md; conditions: RTX 3050, 결과 차 -113 dBc 이하
- 학습에 쓰는 법: 시뮬 상태에서 큰 절대량(위치·시간·위상 누적)만 FP64/상대좌표로, 나머지 FP32 — 소비자 GPU FP64 처리량 한계 회피
- 함정: 4 km 거리에서 샘플당 거리 증분(~5e-5 m)은 float ulp 보다 작음 — 절대 거리를 FP32 로 두면 깨짐(precision_ab.py 주석)

```
the precision-critical ones (absolute range, delay, gate and the waveform
phase difference) use ``H``, everything else ``L``.
- ``ctypedef float float_t``   -> mixed precision (the default build)
- ``ctypedef double float_t``  -> all-FP64, the reference
```

### [su2code/SU2](../../analyses/su2code__SU2.md)

- 근거: [Common/include/code_config.hpp · using su2mixedfloat = float (USE_MIXED_PRECISION)](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/code_config.hpp), [Common/include/linear_algebra/CSysSolve.hpp · LinSysSol_tmp.PassiveCopy](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/linear_algebra/CSysSolve.hpp)
- 학습에 쓰는 법: 암시적 스텝의 선형 풀이는 행렬을 FP32로 두고 비선형 잔차는 FP64로 계산해 대역폭을 반으로 줄인다
- 함정: AD 빌드에서는 완전 단정밀도 금지(USE_SINGLE_PRECISION 해제)

