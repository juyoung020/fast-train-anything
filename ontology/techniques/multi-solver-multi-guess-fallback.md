# 초기값 여러 개 x 풀이기 여러 개 순차 재시도 (`multi-solver-multi-guess-fallback`)

- 분류: `convergence-control`
- 병목: `correctness-risk`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- 근거: [turboflow/axial_turbine/performance_analysis.py · compute_single_operation_point](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py)
- 학습에 쓰는 법: 시뮬 초기화·트림이 가끔 실패할 때 hybr→lm 같은 대체 풀이기와 대체 초기값을 정해진 순서로 돌려 학습 루프가 멈추지 않게 한다
- 함정: 실패한 시도가 많으면 벽시계 시간이 크게 늘어남(실패 비용이 숨음)

```
solver_methods = [solver_options["method"]] + [method for method in SOLVER_MAP.keys() if method != solver_options["method"]]
for initial_guess in initial_guesses:
    ...
    for method in solver_methods:
        solver = psv.NonlinearSystemSolver(problem, **solver_options, logger = logger)
        ...
        if solver.success:
            break
```

