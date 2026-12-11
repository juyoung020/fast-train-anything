# 2D 익형 공력을 사전 계산 맵에서 보간(점성 결합) (`precomputed-airfoil-maps`)

- 분류: `memory-layout`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [iff-gsc/LADAC](../../analyses/iff-gsc__LADAC.md)

- 근거: [aerodynamics/vlm_wing/airfoil/wingAirfoilMapInterpCoeff.m · wingAirfoilMapInterpCoeff](https://github.com/iff-gsc/LADAC/blob/1a295a82ecdf70acfc296e959cc011cf12eedbf4/aerodynamics/vlm_wing/airfoil/wingAirfoilMapInterpCoeff.m)
- 학습에 쓰는 법: 단면 공력을 표로 두고 보간해 시뮬 스텝마다 패널법을 돌리지 않는다.
- 함정: 정상 해석은 수렴까지 반복(README)

