# 솔버 최대 시간을 샘플 주기 Ts 로 제한 (`limit-solve-time`)

- 분류: `convergence-control`
- 병목: `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- 근거: [src/general.jl · limit_solve_time](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/general.jl)
- 학습에 쓰는 법: 실시간 루프(또는 학습 중 교사 MPC)에서 꼬리 지연을 주기 안으로 묶는다.
- 함정: 시간 초과 해는 준최적 - getinfo 로 상태 확인

