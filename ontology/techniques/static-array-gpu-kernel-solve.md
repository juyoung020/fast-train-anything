# StaticArrays·ImmutableNonlinearProblem 기반 SimpleNonlinearSolve를 KernelAbstractions.@kern… (`static-array-gpu-kernel-solve`)

- 분류: `kernel-structure`
- 병목: `launch-overhead`, `memory-bandwidth`
- 사용 저장소: 1개

다른 이름: StaticArrays·ImmutableNonlinearProblem 기반 SimpleNonlinearSolve를 KernelAbstractions.@kernel 1회 실행 안에 내장해 대규모 파라미터 스윕 GPU 병렬화

## 사례

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- 근거: [lib/SimpleNonlinearSolve/src/SimpleNonlinearSolve.jl · AbstractSimpleNonlinearSolveAlgorithm](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/SimpleNonlinearSolve/src/SimpleNonlinearSolve.jl), [docs/src/tutorials/nonlinear_solve_gpus.md · parallel_nonlinearsolve_kernel!](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/docs/src/tutorials/nonlinear_solve_gpus.md)
- 학습에 쓰는 법: 수천~수만 개 파라미터·초기조건에 대해 소형 비선형 평형·암시적 스텝을 동시에 풀 때 연산별 GPU 커널 호출 오버헤드를 단일 융합 커널로 제거한다.
- 함정: GPU 커널 내부는 동적 힙 할당·동적 디스패치가 금지되므로 StaticArrays, ImmutableNonlinearProblem, Float32, SimpleNonlinearSolve 계열만 사용해야 하며 200방정식 이하 소형 시스템에 적합함

```
@kernel function parallel_nonlinearsolve_kernel!(result, @Const(prob), @Const(alg))
    i = @index(Global)
    prob_i = SciMLBase.remake(prob; p = prob.p[i])
    sol = NLS.solve(prob_i, alg)
    @inbounds result[i] = sol.u
end
```

