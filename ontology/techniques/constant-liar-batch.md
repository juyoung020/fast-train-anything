# 실행 중(RUNNING) 시행을 나쁜 값으로 간주해 병렬 워커가 같은 근처를 제안하지 않게(기본 켜짐) (`constant-liar-batch`)

- 분류: `hyperparameter-optimization`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: Constant Liar 로 비동기 병렬 제안 / 실행 중(RUNNING) 시행을 나쁜 값으로 간주해 병렬 워커가 같은 근처를 제안하지 않게(기본 켜짐)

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

### [optuna/optuna](../../analyses/optuna__optuna.md)

- 근거: [optuna/samplers/_tpe/sampler.py · TPESampler.__init__ (constant_liar=True)](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/samplers/_tpe/sampler.py)
- 학습에 쓰는 법: GPU 여러 장에서 동시에 HPO 할 때 중복 제안을 막는다.
- 함정: 비정상 종료로 남은 '좀비' RUNNING 시행도 회피 대상이 됨 — RDB heartbeat 로 FAIL 처리

