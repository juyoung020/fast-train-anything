# 표 함수 보간 인덱스를 스칼라는 bisect, 배열은 searchsorted 로 (`table-interp-search`)

- 분류: `memory-layout`
- 병목: `algorithmic-complexity`, `branch-divergence`, `cache-miss`, `python-overhead`, `wallclock-eval-cost`
- 사용 저장소: 11개

다른 이름: Mach×받음각 CSV 표 보간으로 항력·안정성 계산 대체 / hifi F-16 계수표 삼선형·이선형 보간(searchsorted) / searchsorted 식 bracket + 같은 축 계수끼리 인덱스 공유 / 공력 계수 1D/2D 테이블을 partition_point 이분 탐색 + 쌍선형 보간, 범위 밖은 클램프·플래그 / 공력 계수 테이블을 import 시 1회 로드해 보간기 객체로 고정 / 균등(선형·로그) 격자 이분 탐색 + 쌍삼차(bicubic) 또는 테일러 외삽(TTSE) 표 보간 / 데이터킷 응답면 - 선형·RBF·RBF-map·RBF-linear 보간 방법을 열별로 선택 / 엔진 덱(마하·고도·스로틀) 표를 구조/반구조 격자 메타모델로 보간, 스로틀 정규화·아이들 외삽 전처리 / 이득 스케줄링 PID/LQR 이득을 HDF5 격자 + 보간 조회 / 표 보간은 선형 탐색(O(n)) + 끝점 클램프(외삽 없음) / 표 함수 보간 인덱스를 스칼라는 bisect, 배열은 searchsorted 로

## 사례

### [CoolProp/CoolProp](../../analyses/CoolProp__CoolProp.md)

- 근거: [src/Backends/Tabular/BicubicBackend.h · BicubicBackend (A^{-1} 16x16 사전 역행렬)](https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/src/Backends/Tabular/BicubicBackend.h), [src/Backends/Tabular/TTSEBackend.h · TTSEBackend](https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/src/Backends/Tabular/TTSEBackend.h)
- 효과: claim: v4 대비 약 4배; source: Web/coolprop/Tabular.rst; conditions: 저수준 인터페이스
- 학습에 쓰는 법: 대기·추진·공력 계수 등 비싼 모델을 사전 표 + 쌍삼차 계수(셀별 16개 사전계산)로 대체
- 함정: 기본 200x200 격자는 임계점 부근 셀이 거칠어(CO2 약 14 K) 오차의 주원인
- 함정: 상경계를 가로지르는 셀은 정확도 급락

### [JSBSim-Team/jsbsim](../../analyses/JSBSim-Team__jsbsim.md)

- 근거: [src/math/FGTable.cpp · FGTable::GetValue(double key) — This is a linear search, the algorithm is O(n)](https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/math/FGTable.cpp)
- 학습에 쓰는 법: 표 기반 공력 이식 시 탐색 방식은 바꾸되 클램프·보간 공식은 그대로
- 함정: GPU 에서 선형 탐색은 개체마다 반복 수가 달라 분기 발산 — 이분/균등격자 인덱스로 교체 필요(추정, 우리 이식판 기법 참조)
- 함정: 끝점 클램프 동작을 이식판에서도 똑같이 지켜야 비트 대조 통과

```
if (key <= Data[2]) return Data[3];
else if (key >= Data[2*nRows]) return Data[2*nRows+1];
unsigned int r = 2;
while (Data[2*r] < key) r++;
```

### [OpenMDAO/Aviary](../../analyses/OpenMDAO__Aviary.md)

- 근거: [aviary/subsystems/propulsion/engine_deck.py · EngineDeck._normalize_throttle / _extrapolate (packed_data)](https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/subsystems/propulsion/engine_deck.py), [aviary/utils/data_interpolator_builder.py · build_data_interpolator (method='slinear', structured)](https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/utils/data_interpolator_builder.py)
- 학습에 쓰는 법: 추진·공력 테이블을 정규화·패킹해 격자 보간으로(RL 시뮬 테이블 보간과 동일)
- 함정: slinear 는 미분이 불연속 — 기울기 기반 최적화 수렴에 영향(추정)

```
# Builder for openMDAO metamodel components ... structured grid format if possible,
# otherwise a semistructured grid is assumed.
```

### [RocketPy-Team/RocketPy](../../analyses/RocketPy-Team__RocketPy.md)

- 근거: [rocketpy/mathutils/_calc/polation_1d.py · bisect_left / np.searchsorted + clip](https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/rocketpy/mathutils/_calc/polation_1d.py)
- 학습에 쓰는 법: 추력·공력 표 보간에서 스칼라 경로와 벡터 경로를 나눠 파이썬 오버헤드를 줄인다.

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

### [nasa/cape](../../analyses/nasa__cape.md)

- 근거: [cape/dkit/rdb.py · RESPONSE_METHODS / RBF_METHODS](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/dkit/rdb.py)
- 학습에 쓰는 법: CFD 공력 데이터베이스를 RBF/선형 응답면으로 만들어 비행 시뮬에서 조회

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- 근거: [core/src/main/java/info/openrocket/core/aerodynamics/LookupTableDragCalculator.java · calculateDrag (table.interpolate(mach, aoaDegrees, "cd"))](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/aerodynamics/LookupTableDragCalculator.java), [core/src/main/java/info/openrocket/core/aerodynamics/LookupTableStabilityCalculator.java · LookupTableStabilityCalculator](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/aerodynamics/LookupTableStabilityCalculator.java)
- 학습에 쓰는 법: Barrowman 부품별 계산을 표 한 번 조회로 바꾸는 패턴 — GPU 환경에서도 같은 구조로 계수표를 상주시킨다.
- 함정: 축방향 변환 다항식(AXIAL_POLY1/2)은 static 블록에서 한 번만 계산 — 표만 바꿔선 그 근사가 안 바뀜

### [viccuad/avian_fdm](../../analyses/viccuad__avian_fdm.md)

- 근거: [src/components/aero_coeff/interpolation.rs · bilerp](https://github.com/viccuad/avian_fdm/blob/be5cd30eacc7de1976fc33e9c679df259b845c45/src/components/aero_coeff/interpolation.rs)
- 학습에 쓰는 법: 공력 테이블 질의를 f32 연속 배열 이분 탐색으로 해 스텝당 비용을 수십~수백 ns 로 묶는다.
- 함정: 클램프 발생을 CoeffFlags 로 기록해 조용한 외삽을 로깅(clamp_flagged, log_new_clamps)

```
.partition_point(|&r| r <= angle_rad)
...
.partition_point(|&c| c <= re)
```

### [xuecy22/AeroPlanax](../../analyses/xuecy22__AeroPlanax.md)

- 근거: [envs/core/simulators/fighterplane/aero_data.py · trilinear_interp / bilinear_interp / linear_interp (jnp.searchsorted)](https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/envs/core/simulators/fighterplane/aero_data.py)
- 학습에 쓰는 법: 계수표 보간은 축 인덱스를 한 번 구해 여러 표에 재사용하면 더 싸다.
- 함정: 표마다 searchsorted 를 반복 — 같은 축(alpha, beta) 인덱스를 공유하지 않음

