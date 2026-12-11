# Eisenstat-Walker forcing term으로 비선형 잔차 크기에 맞춰 Krylov 선형풀이 허용오차를 적응 완화 (`eisenstat-walker-inexact-newton`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- 근거: [lib/NonlinearSolveFirstOrder/src/eisenstat_walker.jl · EisenstatWalkerForcing2](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveFirstOrder/src/eisenstat_walker.jl)
- 학습에 쓰는 법: 대규모 PDE·암시적 시뮬레이션의 Newton-Krylov 풀이에서 초기 반복의 불필요한 내부 GMRES 반복을 줄이면서 수렴 말기 2차 수렴 속도를 유지한다.
- 함정: forcing term이 너무 느슨하면 뉴턴 방향 정확도가 떨어져 선탐색 실패가 늘고, 너무 엄격하면 해에서 먼 초기 반복에서 과풀이(over-solving)가 발생함

```
# η_k = γ * (||r_k|| / ||r_{k-1}||)^α with safeguard η_k = max(η_k, γ * η_{k-1}^α)
```

