# 서로 독립인 RK 단계 두 개를 SIMD 벡터 하나로 묶어 RHS 동시 평가 (`simd-stage-pairing`)

- 분류: `vectorization`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SciML/OrdinaryDiffEq.jl](../../analyses/SciML__OrdinaryDiffEq.jl.md)

- 근거: [lib/OrdinaryDiffEqSIMDRK/src/perform_step.jl · perform_step!(MER5v2ConstantCache), (f::ODEFunction)(v::AbstractArray{<:AbstractSIMD})](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqSIMDRK/src/perform_step.jl)
- 학습에 쓰는 법: 작은 상태 시뮬에서 RK 단계 병렬성을 SIMD 레인으로 써 개체당 지연을 줄인다
- 함정: RHS가 SIMD 원소형을 받도록 일반화돼야 함(타입 해적질로 ODEFunction 호출 확장)
- 함정: 단계 의존성이 쌍 단위로 독립인 전용 테이블(MER5v2·MER6v2·RK6v4)이 필요

```
using VectorizationBase, SLEEFPirates
# c_$(x)_$(x+1) = Vec(c_$(x), c_$(x+1)); k_$(x)_$(x+1) = f(uprev + dt*(...), p, t + c*dt)
```

