# 하위 모델이 부모 평탄 상태 벡터의 뷰를 공유 (`hierarchical-state-views`)

- 분류: `memory-layout`
- 병목: `memory-roundtrip`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- 근거: [lib/FlightCore/src/modeling.jl · Model (constructor)](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/modeling.jl), [lib/FlightCore/src/sim.jl · f_ode_wrapper!](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/sim.jl)
- 학습에 쓰는 법: 복합 환경(기체+엔진+기어+제어기)의 상태를 하나의 연속 버퍼에 두고 하위 모듈은 뷰로 접근하면 적분기와 복사 1회로 연결된다
- 함정: Model 의 u/x/ẋ/s 필드는 const — 재할당하면 계층 참조가 깨짐(주석 명시)

```
child_properties = map((y, u, ẋ, x, s), (Y, U, Ẋ, X, S)) do parent_property, T
    if child_name in propertynames(parent_property)
        getproperty(parent_property, child_name)   # ComponentArray view
...
has_x(mdl) && (mdl.x .= u)   # integrator state -> model, one broadcast copy
f_ode!(mdl)
has_x(mdl) && (u̇ .= mdl.ẋ)
```

