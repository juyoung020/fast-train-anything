# 라틴 하이퍼큐브 표본 중 잔차가 가장 작은 것을 초기값으로 (`lhs-initial-guess-screening`)

- 분류: `warm-start-continuation`
- 병목: `correctness-risk`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- 근거: [turboflow/axial_turbine/performance_analysis.py · get_initial_guess](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py), [turboflow/axial_turbine/design_optimization.py · init_gradient_based](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/design_optimization.py)
- 학습에 쓰는 법: 풀이기 실행 전 잔차 노름만 싸게 평가해 시작점을 고르는 2단계 전략. 시뮬 초기조건·파라미터 추정 시작점 고르기에 그대로 쓸 수 있다
- 함정: 잔차 평가 한 번은 싸지만 표본 수만큼 물성(CoolProp) 호출이 늘어남
- 함정: 설계 최적화는 같은 LHS를 다중 시작점(multistart)으로 씀

```
heuristic_inputs = latin_hypercube_sampling(bounds, n_samples)
for heuristic_input in heuristic_inputs:
    ...
    residual = problem.residual(x0)
    norm_residuals = np.append(norm_residuals, np.linalg.norm(residual))
heuristic_input = heuristic_inputs[np.nanargmin(norm_residuals)]
```

