# 소형 상태·야코비안을 StaticArrays(SVector/SMatrix)로 스택 할당 (`static-small-matrices`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `memory-capacity`, `memory-roundtrip`, `python-overhead`
- 사용 저장소: 3개

다른 이름: 3x3 회전·3벡터를 StaticArrays(SMatrix/SVector)로 스택 할당 / StaticArrays 고정 크기 벡터·행렬로 소형 선형대수 / 소형 상태·야코비안을 StaticArrays(SVector/SMatrix)로 스택 할당

## 사례

### [JuliaDynamics/DynamicalSystems.jl](../../analyses/JuliaDynamics__DynamicalSystems.jl.md)

- 근거: [test/benchmarks/qr_vs_staticqr.jl · lyapunovspectrum_static](https://github.com/JuliaDynamics/DynamicalSystems.jl/blob/f5d5ad3ad6a6dc16a9a9ec3a7072071b3670b381/test/benchmarks/qr_vs_staticqr.jl), [test/benchmarks/Mutable_vs_Immutable.jl · eom_towel](https://github.com/JuliaDynamics/DynamicalSystems.jl/blob/f5d5ad3ad6a6dc16a9a9ec3a7072071b3670b381/test/benchmarks/Mutable_vs_Immutable.jl)
- 효과: claim: 정적 QR 3배 빠르고 할당 0; source: test/benchmarks/qr_vs_staticqr.jl; conditions: 3차원 towel 맵, 1e5 스텝
- 학습에 쓰는 법: 저차원 기체·관절 상태를 고정 크기 값 타입으로 두고 스텝마다 힙 할당을 없앤다(GPU 커널의 레지스터 상주와 같은 발상).
- 함정: 차원이 커지면(대략 수십 이상) 컴파일 시간·코드 크기 폭증

```
@inline function eom_towel(x)
  SVector( 3.8*x1*(1-x1) - 0.05*(x2+0.35)*(1-2*x3), ...)
end
...
K = jac(u)*Q
Q, R = qr(K)
```

### [byuflowlab/SixDOF.jl](../../analyses/byuflowlab__SixDOF.jl.md)

- 근거: [src/frames.jl · Rodrigues](https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/src/frames.jl), [src/frames.jl · ReferenceFrame](https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/src/frames.jl)
- 학습에 쓰는 법: 작은 고정 크기 선형대수는 힙 배열 대신 고정 크기 값 타입(레지스터 상주)으로.

```
return SMatrix{3,3,TF,9}(...)
_identity(::Type{TF}) where TF = SMatrix{3,3,TF,9}(1, 0, 0, 0, 1, 0, 0, 0, 1)
```

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- 근거: [lib/FlightPhysics/src/control.jl · PIVector / Modeling.f_ode!](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightPhysics/src/control.jl)
- 학습에 쓰는 법: 3x3 회전·쿼터니언·소형 제어기 연산은 고정 크기 타입으로 레지스터에 두고 루프 펼침을 컴파일러에 맡긴다

```
input, sat_ext, k_p, k_i, k_l, β_p, bound_lo, bound_hi = map(SVector, (...))
x_i = SVector{N, Float64}(x)
sat_hi = out_free .>= bound_hi
```

