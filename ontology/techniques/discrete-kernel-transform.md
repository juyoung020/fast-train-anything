# 정수·범주 변수를 커널 안에서 반올림·원핫 변환 (`discrete-kernel-transform`)

- 분류: `problem-structure`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [bayesian-optimization/BayesianOptimization](../../analyses/bayesian-optimization__BayesianOptimization.md)

- 근거: [bayes_opt/parameter.py · IntParameter.kernel_transform (np.round), CategoricalParameter](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/parameter.py), [bayes_opt/bayesian_optimization.py · wrap_kernel(Matern(nu=2.5), transform=self._space.kernel_transform)](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/bayesian_optimization.py)
- 학습에 쓰는 법: 정수 하이퍼파라미터를 연속으로 두되 GP 가 계단 함수로 보게 해 중복 제안을 줄인다.

