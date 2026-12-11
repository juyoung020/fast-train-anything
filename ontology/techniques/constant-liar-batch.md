# Constant Liar 로 비동기 병렬 제안 (`constant-liar-batch`)

- 분류: `gradient-free`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [bayesian-optimization/BayesianOptimization](../../analyses/bayesian-optimization__BayesianOptimization.md)

- 근거: [bayes_opt/acquisition.py · ConstantLiar.suggest / _remove_expired_dummies](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/acquisition.py), [examples/async_optimization.py · BayesianOptimizationHandler (tornado 서버 + 작업자 스레드)](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/examples/async_optimization.py)
- 학습에 쓰는 법: GPU 여러 장에서 학습 실행을 동시에 돌릴 때 진행 중 점에 가짜 목표값을 넣어 같은 점이 또 제안되지 않게 한다.
- 함정: 평가 끝난 가짜점은 np.isclose(rtol, atol) 로 실제 점과 맞춰 제거 — 작업자가 제안값을 반올림하면 남아 버림

```
dummy_target = target_space.target.max()     # strategy min/mean/max/float
for dummy in self.dummies:
    dummy_target_space.register(dummy, dummy_target)
self._fit_gp(gp=gp, target_space=dummy_target_space)
```

