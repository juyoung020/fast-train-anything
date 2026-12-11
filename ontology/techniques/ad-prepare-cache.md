# DifferentiationInterface prepare_* 로 AD 준비물·작업 버퍼 1회 생성 후 재사용 (`ad-prepare-cache`)

- 분류: `memory-layout`
- 병목: `memory-capacity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- 근거: [src/controller/nonlinmpc.jl · prepare_gradient / prepare_jacobian / Cache(...)](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/controller/nonlinmpc.jl)
- 학습에 쓰는 법: 매 제어 주기 같은 크기 문제를 미분할 때 테이프·색칠·버퍼를 생성 시 한 번만 만든다.
- 함정: Cache 인자는 듀얼수 타입으로도 쓸 수 있게 DI 가 관리 - 직접 전역 버퍼를 쓰면 AD 타입 불일치

```
J_cache = (Cache(ΔŨ), Cache(x̂0end), Cache(Ue), Cache(Ŷe), ...)
∇J_prep = prepare_gradient(J!, mpc.gradient, mpc.Z̃, J_cache...)
```

