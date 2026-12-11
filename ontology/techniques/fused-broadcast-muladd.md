# @muladd + @.. 융합 브로드캐스트로 단계 갱신 한 루프·FMA (`fused-broadcast-muladd`)

- 분류: `precision`
- 병목: `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SciML/OrdinaryDiffEq.jl](../../analyses/SciML__OrdinaryDiffEq.jl.md)

- 근거: [lib/OrdinaryDiffEqTsit5/src/tsit_perform_step.jl · _ode_addsteps!](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqTsit5/src/tsit_perform_step.jl)
- 학습에 쓰는 법: 상태 갱신을 임시 배열 없이 한 루프로 융합

```
@.. broadcast = false tmp = uprev + dt * (a41 * k1 + a42 * k2 + a43 * k3)
```

