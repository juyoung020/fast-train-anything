# 최대 반복에서 잔차 대부분이 공력 상태에 있으면 부분 수렴으로 인정하고 진행(선택) (`partial-convergence-acceptance`)

- 분류: `convergence-control`
- 병목: `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [luizpancini/AeroBeams.jl](../../analyses/luizpancini__AeroBeams.jl.md)

- 근거: [src/SystemSolver.jl · allowAdvanceThroughUnconvergedAeroStates (aeroResErrorRatio)](https://github.com/luizpancini/AeroBeams.jl/blob/285efa818b70a610ab5d2fcfbece14340ec4bb72/src/SystemSolver.jl)
- 학습에 쓰는 법: 시뮬 스텝이 드물게 수렴 못 할 때 전체 실패 대신 오차가 덜 중요한 하위 상태만 남기고 진행해 꼬리 지연을 끊는다
- 함정: 정확도를 희생하는 옵션이라 결과 검증 필요

