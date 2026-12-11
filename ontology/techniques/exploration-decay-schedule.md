# UCB kappa·EI xi 탐색 계수 감쇠 (`exploration-decay-schedule`)

- 분류: `convergence-control`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [bayesian-optimization/BayesianOptimization](../../analyses/bayesian-optimization__BayesianOptimization.md)

- 근거: [bayes_opt/acquisition.py · UpperConfidenceBound(kappa=2.576, exploration_decay, exploration_decay_delay)](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/acquisition.py)
- 학습에 쓰는 법: 초반 탐색, 후반 활용으로 HPO 예산 배분.

