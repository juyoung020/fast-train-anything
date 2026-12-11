# 평가한 점을 해시 키 캐시로 재평가 방지 (`objective-memo-cache`)

- 분류: `memory-layout`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 7개

다른 이름: 같은 x 에 대한 함수값·기울기 캐시 / 같은 x면 목적·제약·기울기 재계산 생략 / 같은 점 재평가를 정확 키 캐시로 제거 / 결정변수가 바뀔 때만 목적·제약의 값+기울기(+헤시안)를 한 번에 계산 / 입력이 같으면 Nexus 재평가 생략 / 탐색 위치(정수 인덱스 튜플) 키로 목적값을 캐시해 재평가 생략 / 평가한 점을 해시 키 캐시로 재평가 방지

## 사례

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- 근거: [src/controller/nonlinmpc.jl · get_nonlinops (update_objective!, update_con!)](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/controller/nonlinmpc.jl), [src/general.jl · isdifferent](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/general.jl)
- 학습에 쓰는 법: 롤아웃이 비싼 궤적 최적화에서 값·기울기·제약을 한 번의 롤아웃으로 함께 구한다.
- 함정: isdifferent 는 !== 비교 - 같은 값이면 재계산 안 함. setmodel! 등 외부 변경 후 force 플래그로 강제 갱신
- 함정: JuMP 가 값과 기울기를 별 콜백으로 부르므로 이 메모가 없으면 예측 롤아웃이 2~3번 반복된다(추정)

```
if isdifferent(Z̃_arg, Z̃_J) || mpc.force∇J[]
    mpc.force∇J[] = false
    Z̃_J .= Z̃_arg
    J[], _ = value_and_gradient!(J!, ∇J, ∇J_prep, grad, Z̃_J, J_cache...)
end
```

### [bayesian-optimization/BayesianOptimization](../../analyses/bayesian-optimization__BayesianOptimization.md)

- 근거: [bayes_opt/target_space.py · _hashable / TargetSpace.probe (x in self → self._cache)](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/target_space.py)
- 학습에 쓰는 법: 비싼 학습 실행 결과를 설정 해시로 저장해 같은 설정 재실행을 막는다.
- 함정: 부동소수 튜플 키라 미세하게 다른 점은 다른 키 — 중복 등록은 기본 예외

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- 근거: [src/gradient_free_optimizers/_memory.py · CachedObjectiveAdapter.__call__](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_memory.py)
- 학습에 쓰는 법: HPO 에서 같은 설정 재시도를 캐시로 막고, 설정을 격자로 이산화해 적중률을 높인다.
- 함정: 탐색 공간을 격자로 이산화했기에 키가 정확히 일치 — 연속 공간이면 적중률 0
- 함정: 잡음 있는 목적(RL 평가)은 캐시가 첫 표본에 고정됨

```
pos_t = tuple(pos)
if self._storage.contains(pos_t):
    return self._storage.get(pos_t), params
else:
    result, params = self._call_objective(pos)
    self._storage.put(pos_t, result)
```

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- 근거: [RCAIDE/Framework/Optimization/Common/Nexus.py · Nexus.evaluate](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Framework/Optimization/Common/Nexus.py)
- 학습에 쓰는 법: 목적·부등식·등식 제약을 따로 묻는 최적화기에서 같은 설계점의 임무 해석을 한 번만 돌린다
- 함정: 매 평가마다 입력 표 전체를 deepcopy

```
if np.all(self.optimization_problem.inputs==self.last_inputs) \
   and self.last_fidelity == self.fidelity_level \
   and self.force_evaluate == False:
    pass
else:
    self._really_evaluate()
```

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- 근거: [pyoptsparse/pyOpt_optimizer.py · Optimizer.cache / _masterFunc2 (np.isclose(x, cache["x"], atol=EPS, rtol=EPS))](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimizer.py)
- 학습에 쓰는 법: 목적·제약·기울기를 따로 요청하는 최적화기에서 같은 x 시뮬을 한 번만 돌린다.
- 함정: x 가 바뀌면 기울기 캐시를 비워야 함 — 코드가 명시적으로 None 처리

```
if not np.isclose(x, self.cache["x"], atol=EPS, rtol=EPS).all() or "funcs" not in self.cache:
    ...  # 사용자 함수 호출
    self.cache["gobj"] = None; self.cache["gcon"] = None
    self.cache["x"] = x.copy()
```

### [turbo-sim/pysolver_view](../../analyses/turbo-sim__pysolver_view.md)

- 근거: [src/pysolver_view/optimization/evaluation.py · OptimizationEvaluation._evaluate_fitness](https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/src/pysolver_view/optimization/evaluation.py)
- 학습에 쓰는 법: 비싼 시뮬레이션을 목적·제약·기울기 콜백이 따로 부르는 최적화(보상 설계·파라미터 추정)에서 같은 x 호출을 한 번으로 줄인다.
- 함정: 허용오차 비교가 아니라 np.array_equal 정확 비교. 아주 작은 FD 스텝·complex-step 탐침이 다른 점으로 취급되도록 일부러 그렇게 함(주석)
- 함정: 목적과 제약을 한 fitness 벡터로 같이 계산해야 효과가 있다

```
if (use_cache and self.cache["x"] is not None
        and np.array_equal(point, self.cache["x"])):
    return self.cache["fitness"].copy()
```

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- 근거: [turboflow/pysolver_view/optimization.py · OptimizationSolver.fitness](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/pysolver_view/optimization.py), [turboflow/pysolver_view/optimization.py · OptimizationSolver.gradient](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/pysolver_view/optimization.py)
- 학습에 쓰는 법: scipy처럼 목적·제약·기울기를 따로 묻는 최적화기에 모델 한 번 평가 결과를 나눠 주면 평가 횟수가 1/3 수준으로 준다(추정)
- 함정: 유한차분 중 호출(called_from_grad)은 캐시를 갱신하지 않게 분리해야 캐시가 깨지지 않음

```
if np.array_equal(x, self.cache["x"]):
    return self.cache["fitness"]
...
if np.array_equal(x, self.cache["x_jac"]):
    return self.cache["gradient"]
```

