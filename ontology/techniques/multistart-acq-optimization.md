# 무작위 대량 표본 → 상위 시드에서 L-BFGS-B 다중 시작 (`multistart-acq-optimization`)

- 분류: `gradient-based`
- 병목: `algorithmic-complexity`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [bayesian-optimization/BayesianOptimization](../../analyses/bayesian-optimization__BayesianOptimization.md)

- 근거: [bayes_opt/acquisition.py · AcquisitionFunction._acq_min / _random_sample_minimize / _smart_minimize](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/acquisition.py)
- 학습에 쓰는 법: HPO 획득함수(싸지만 다봉)는 벡터화 무작위 스캔으로 좋은 시작점을 고르고 국소 최적화로 다듬는다.
- 함정: L-BFGS-B 가 수치 미분을 써서 차원 d 마다 GP 예측 d+1 회 — 고차원에서 비싸짐(추정)

```
x_tries = space.random_sample(n_random)      # 기본 10_000, 벡터화 평가 한 번
ys = acq(x_tries)
idxs = np.argsort(ys)[:n_x_seeds]            # 기본 n_smart=10
for x_try in x_seeds:
    res = minimize(acq, x_try, bounds=continuous_bounds, method="L-BFGS-B")
```

