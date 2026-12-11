# 정수 배수 하위 샘플링으로 다중 주기 이산 갱신 (`multirate-subsampled-update`)

- 분류: `divergence`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- 근거: [lib/FlightCore/src/modeling.jl · Subsampled](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/modeling.jl), [lib/FlightCore/src/modeling.jl · f_periodic!(::Conditional, ...)](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/modeling.jl)
- 학습에 쓰는 법: 물리는 빠른 dt, 제어·관측은 K 배 느린 주기로 돌려 정책 호출·센서 계산 횟수를 줄인다(공유 카운터 1개로 판정)
- 함정: Δt 는 연속 적분 dt 와 별개, Inf 금지(주석)

```
struct Subsampled{D <: ModelDefinition} <: ModelDefinition
    md::D
    K::Int #parent-relative sampling period multiplier
end
(mdl._n[] % mdl._N == 0) && f_periodic!(Unconditional(), mdl, args...)
```

