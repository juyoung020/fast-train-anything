# 정적 튜플 폴리아고리즘 사다리로 고속 준뉴턴→강건 신뢰영역 순 에스컬레이션 및 성공 알고리즘 기억(retain_best) (`polyalgorithm-warm-retain`)

- 분류: `algo-selection`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- 근거: [lib/NonlinearSolveBase/src/polyalg.jl · NonlinearSolvePolyAlgorithm](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/polyalg.jl), [src/poly_algs.jl · FastShortcutNonlinearPolyalg](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/src/poly_algs.jl), [src/default.jl · SciMLBase.__solve](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/src/default.jl)
- 학습에 쓰는 법: 문제 난이도가 스텝마다 변하는 시뮬레이션·DAE 초기화에서 쉬운 스텝은 빠른 방법으로 통과하고 어려운 스텝만 신뢰영역·LM으로 자동 전환한다.
- 함정: 첫 빠른 알고리즘이 발산하기까지 평가 비용을 허비할 수 있으므로, 반복 호출 워크로드에서는 retain_best 캐시와 적절한 u0_len 분기가 중요함

```
start_index = u0_len !== nothing ? (u0_len ≤ 25 ? 3 : 1) : 1
# retain_best = true remembers winning subalgorithm across reinit! and re-probes every 8th solve
```

