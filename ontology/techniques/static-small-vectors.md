# StaticArrays 고정 크기 벡터·행렬로 소형 선형대수 (`static-small-vectors`)

- 분류: `linear-algebra`
- 병목: `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- 근거: [lib/FlightPhysics/src/control.jl · PIVector / Modeling.f_ode!](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightPhysics/src/control.jl)
- 학습에 쓰는 법: 3x3 회전·쿼터니언·소형 제어기 연산은 고정 크기 타입으로 레지스터에 두고 루프 펼침을 컴파일러에 맡긴다

```
input, sat_ext, k_p, k_i, k_l, β_p, bound_lo, bound_hi = map(SVector, (...))
x_i = SVector{N, Float64}(x)
sat_hi = out_free .>= bound_hi
```

