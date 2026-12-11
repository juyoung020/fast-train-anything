# 여러 획득함수를 softmax 이득으로 고르는 포트폴리오 (`gp-hedge-portfolio`)

- 분류: `algo-selection`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [bayesian-optimization/BayesianOptimization](../../analyses/bayesian-optimization__BayesianOptimization.md)

- 근거: [bayes_opt/acquisition.py · GPHedge._sample_idx_from_softmax_gains / _update_gains](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/acquisition.py)
- 학습에 쓰는 법: UCB/EI/PI 중 무엇이 맞는지 모를 때 문제별로 자동 선택.

