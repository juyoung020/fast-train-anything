# 이득 스케줄링 PID/LQR 이득을 HDF5 격자 + 보간 조회 (`table-interp-search`)

- 분류: `memory-layout`
- 병목: `algorithmic-complexity`, `branch-divergence`, `python-overhead`, `wallclock-eval-cost`
- 사용 저장소: 5개

다른 이름: Mach×받음각 CSV 표 보간으로 항력·안정성 계산 대체 / searchsorted 식 bracket + 같은 축 계수끼리 인덱스 공유 / 공력 계수 테이블을 import 시 1회 로드해 보간기 객체로 고정 / 균등(선형·로그) 격자 이분 탐색 + 쌍삼차(bicubic) 또는 테일러 외삽(TTSE) 표 보간 / 이득 스케줄링 PID/LQR 이득을 HDF5 격자 + 보간 조회

## 사례

### [CoolProp/CoolProp](../../analyses/CoolProp__CoolProp.md)

- 근거: [src/Backends/Tabular/BicubicBackend.h · BicubicBackend (A^{-1} 16x16 사전 역행렬)](https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/src/Backends/Tabular/BicubicBackend.h), [src/Backends/Tabular/TTSEBackend.h · TTSEBackend](https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/src/Backends/Tabular/TTSEBackend.h)
- 효과: claim: v4 대비 약 4배; source: Web/coolprop/Tabular.rst; conditions: 저수준 인터페이스
- 학습에 쓰는 법: 대기·추진·공력 계수 등 비싼 모델을 사전 표 + 쌍삼차 계수(셀별 16개 사전계산)로 대체
- 함정: 기본 200x200 격자는 임계점 부근 셀이 거칠어(CO2 약 14 K) 오차의 주원인
- 함정: 상경계를 가로지르는 셀은 정확도 급락

### [TensorAeroSpace/TensorAeroSpace](../../analyses/TensorAeroSpace__TensorAeroSpace.md)

- 근거: [tensoraerospace/aerospacemodel/f16/nonlinear/angular/aero.py · _interp_cx](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/aerospacemodel/f16/nonlinear/angular/aero.py)
- 학습에 쓰는 법: 테이블은 미리 로드하되 학습용 대량 스텝은 배치 질의 또는 GPU 테이블 보간으로 옮겨야 한다.
- 함정: 매 호출 np.array([[...]]) 생성 후 float 변환하는 스칼라 질의라 호출당 파이썬 오버헤드가 크다(_interp3)
- 함정: MATLAB csaps(평활 스플라인)와 달리 보간 스플라인이라 격자점에서 ~1e-4 차이, 궤적 비트 일치 안 됨(모듈 docstring)

```
_cx = np.load(AERO_TABLE_DIR / "getcx.npz")
_interp_cx = RegularGridInterpolator(
    (_cx_alpha1, _cx_beta1, _cx_fi1), _cx["Cx1"], method="cubic", bounds_error=False)
```

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- 근거: [lib/FlightPhysics/src/control.jl · build_interps](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightPhysics/src/control.jl)
- 학습에 쓰는 법: 오프라인 LQR 설계 결과를 표로 저장해 실행 중에는 보간만 하므로 Riccati 풀이가 루프에서 빠진다(전문가 정책·기준 제어기로 사용)
- 함정: 격자 밖은 Flat 외삽

```
(mode, scaling) = length(r) > 1 ? (BSpline(Linear()), r) : (NoInterp(), 1:1)
interps = [extrapolate(scale(interpolate(getproperty(nt_points, p), tuple(mode...)), scaling...), Flat())
```

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- 근거: [jsbsim_f16_cuda/fused_core.py · bracket / lerp_t / interp2 / _aero_code (a1i, a2r)](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py)
- 학습에 쓰는 법: 공력·엔진 표처럼 같은 축을 공유하는 계수가 많으면 축 인덱스를 한 번만 찾고 모든 표에서 재사용한다.

```
code.append(f"    int a1i{i}; REAL a1t{i}; bracket(A1BP{i}, {n}, X_{var}, a1i{i}, a1t{i});\n")
```

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- 근거: [core/src/main/java/info/openrocket/core/aerodynamics/LookupTableDragCalculator.java · calculateDrag (table.interpolate(mach, aoaDegrees, "cd"))](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/aerodynamics/LookupTableDragCalculator.java), [core/src/main/java/info/openrocket/core/aerodynamics/LookupTableStabilityCalculator.java · LookupTableStabilityCalculator](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/aerodynamics/LookupTableStabilityCalculator.java)
- 학습에 쓰는 법: Barrowman 부품별 계산을 표 한 번 조회로 바꾸는 패턴 — GPU 환경에서도 같은 구조로 계수표를 상주시킨다.
- 함정: 축방향 변환 다항식(AXIAL_POLY1/2)은 static 블록에서 한 번만 계산 — 표만 바꿔선 그 근사가 안 바뀜

