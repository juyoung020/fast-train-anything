# 정밀도 필요한 양(거리·지연·위상차)만 FP64, 나머지 FP32 (`mixed-precision-refinement`)

- 분류: `precision`
- 병목: `fp64-throughput`, `memory-bandwidth`
- 사용 저장소: 2개

다른 이름: 잔차·갱신은 FP64, 행렬·전처리·Krylov 는 FP32(MixedF32) 또는 비대각 FP16(MixedF16) + 반복 개선 / 정밀도 필요한 양(거리·지연·위상차)만 FP64, 나머지 FP32

## 사례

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

