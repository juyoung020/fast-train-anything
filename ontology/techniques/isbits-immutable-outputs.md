# 출력은 스택 할당 isbits 불변 구조체로 (`isbits-immutable-outputs`)

- 분류: `memory-layout`
- 병목: `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- 근거: [lib/FlightCore/src/modeling.jl · Model (isbits 경고)](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/modeling.jl), [lib/FlightPhysics/src/control.jl · PIVectorY](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightPhysics/src/control.jl)
- 학습에 쓰는 법: 관측·보상 구조체를 고정 크기 SVector/isbits 로 두면 매 스텝 힙 할당 없이 배치 버퍼로 복사된다
- 함정: 로그 저장은 SavingCallback 에서 deepcopy(mdl.y) — isbits 면 값 복사로 끝남

```
if !isbits(y)
    @warn "The output defined for $D is not an isbits type.
    For performance reasons, it is strongly recommended to use a concrete,
    immutable, stack-allocated type as Model output"
```

