# 비정상 동역학을 정상 해 + 1차 저역통과(지수 가중)로 대체 (`quasi-steady-lowpass-rom`)

- 분류: `model-reduction`
- 병목: `compute-bound`, `iteration-count`
- 사용 저장소: 1개

## 사례

### [sandialabs/UnsteadyKineticRotorDynamics.jl](../../analyses/sandialabs__UnsteadyKineticRotorDynamics.jl.md)

- 근거: [src/UnsteadyKineticRotorDynamics.jl · _filter_outputs! (prev .= prev .* w .+ cur .* (1-w))](https://github.com/sandialabs/UnsteadyKineticRotorDynamics.jl/blob/73faed7239206b012e98d62e2f5787abe978d0b8/src/UnsteadyKineticRotorDynamics.jl), [docs/src/theory.md · Low-Pass Filter (w = exp(-dt / tau_near), tau_dim = tau * Rtip / V_wake_old)](https://github.com/sandialabs/UnsteadyKineticRotorDynamics.jl/blob/73faed7239206b012e98d62e2f5787abe978d0b8/docs/src/theory.md)
- 학습에 쓰는 법: 비싼 비정상 공력 모델 대신 정상 룩업/해 + 1차 지연으로 학습용 시뮬 스텝을 싸게 만든다.
- 함정: 시간 상수 2개(tau_near, tau_far)는 보정해야 하는 경험 파라미터 — 물리 검증 데이터 대조는 저장소에 없음
- 함정: w=exp(-dt/τ) 형이라 dt 가 커도 안정(무조건 안정한 지수 적분) — 대신 정확도는 정상 해의 품질에 묶임

```
prev_Np .= prev_Np .* w .+ cur_Np .* wp
```

