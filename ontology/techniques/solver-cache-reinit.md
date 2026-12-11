# init으로 만든 솔버 캐시를 reinit!(u0, p, 경계)로 재사용해 반복 풀이·웜스타트 (`solver-cache-reinit`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SciML/Optimization.jl](../../analyses/SciML__Optimization.jl.md)

- 근거: [lib/OptimizationBase/src/cache.jl · OptimizationCache](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/cache.jl), [docs/src/tutorials/reusage_interface.md · reinit!](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/docs/src/tutorials/reusage_interface.md)
- 학습에 쓰는 법: 파라미터 스윕·온라인 MPC에서 매번 문제·AD 준비를 새로 만들지 말고 캐시를 재초기화해 이전 해에서 시작.

```
cache = OptimizationBase.init(prob, Optim.BFGS())
sol = OptimizationBase.solve!(cache)
cache = OptimizationBase.reinit!(cache; p = [2.0, 50.0])
sol2 = OptimizationBase.solve!(cache)
```

