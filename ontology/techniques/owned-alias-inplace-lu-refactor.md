# 초기 1회 복사한 소유 버퍼에 alias_A=true를 넘겨 이후 밀집 LU 재분해를 인플레이스(lu!)로 수행하고 O(n^2) 매 반복 할당 제거 (`owned-alias-inplace-lu-refactor`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- 근거: [lib/NonlinearSolveBase/src/linear_solve.jl · construct_linear_solver](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/linear_solve.jl), [lib/NonlinearSolveBase/src/linear_solve.jl · alias_A_for_refactorization](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/linear_solve.jl), [lib/NonlinearSolveBase/src/jacobian.jl · FixedShapeJacobianDestination](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/jacobian.jl)
- 학습에 쓰는 법: 뉴턴 반복 루프 안에서 선형풀이기 재분해·야코비안 reshape 시 발생하는 매 반복 힙 할당을 제거해 GC 압력과 지연 분산을 없앤다.
- 함정: 인플레이스 lu!가 버퍼를 파괴하므로 매 재분해 전 set_lincache_A!에서 copyto!로 전체 갱신을 보장해야 하며, LinearSolve 4.2 미만에서는 할당 절감 경로가 비활성화됨

```
elseif alias_A_for_refactorization(linsolve, A)
    linprob = LinearProblem(copy(A), b, LinearSolveParameters(u_fixed, p); u0 = u_cache)
    alias = LinearAliasSpecifier(alias_A = true, alias_b = false)
```

