# FSAL(마지막 단계 f를 다음 스텝 첫 단계로 재사용) (`fsal-reuse`)

- 분류: `algo-selection`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SciML/OrdinaryDiffEq.jl](../../analyses/SciML__OrdinaryDiffEq.jl.md)

- 근거: [lib/OrdinaryDiffEqSIMDRK/src/perform_step.jl · initialize! (fsalfirst, fsallast)](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqSIMDRK/src/perform_step.jl)
- 학습에 쓰는 법: Tsit5/DP5 류 적분기로 스텝당 RHS 호출 1회 절약

```
integrator.fsalfirst = integrator.f(integrator.uprev, integrator.p, integrator.t) # Pre-start fsal
```

