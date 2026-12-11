# 평가한 점을 해시 키 캐시로 재평가 방지 (`objective-memo-cache`)

- 분류: `memory-layout`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 3개 · 씨앗 목록에 없는 새 기법

다른 이름: 같은 x 에 대한 함수값·기울기 캐시 / 결정변수가 바뀔 때만 목적·제약의 값+기울기(+헤시안)를 한 번에 계산 / 평가한 점을 해시 키 캐시로 재평가 방지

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

