# 고유값 추정으로 강성 감지해 양해↔음해 솔버 자동 전환(연속 횟수 히스테리시스) (`auto-stiffness-switching`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SciML/OrdinaryDiffEq.jl](../../analyses/SciML__OrdinaryDiffEq.jl.md)

- 근거: [lib/OrdinaryDiffEqDefault/src/default_alg.jl · is_stiff, default_autoswitch, stiffchoice, nonstiffchoice](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqDefault/src/default_alg.jl)
- 학습에 쓰는 법: 시뮬 상태가 접촉·고강성 구간에 들어갈 때만 음해 적분으로 바꿔 평균 스텝 비용을 낮춘다
- 함정: 비매끄러운 RHS는 고유값 추정이 0/0 NaN — NaN-safe 비교로 강성 쪽으로 보냄
- 함정: 연속 판정 횟수로 전환해 진동(왕복 전환) 방지

```
stiffness = abs(eigen_est * dt / STABILITY_SIZES[nonstiffchoice(reltol)])
bool = !(stiffness <= os * tol)   # NaN이면 강성으로 간주
# stiffchoice: len>500 → KrylovFBDF, len>50 → FBDF, 작은 계·저허용오차 → Rodas5P, 그 외 Rosenbrock23
```

