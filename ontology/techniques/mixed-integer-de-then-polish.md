# 혼합 정수 공간은 시드 넣은 차분진화 후 연속 변수만 국소 다듬기 (`mixed-integer-de-then-polish`)

- 분류: `algo-selection`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [bayesian-optimization/BayesianOptimization](../../analyses/bayesian-optimization__BayesianOptimization.md)

- 근거: [bayes_opt/acquisition.py · _smart_minimize (DifferentialEvolutionSolver, polish=False, init=xinit, continuous_acq)](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/acquisition.py)
- 학습에 쓰는 법: 배치 크기·층 수(정수)와 학습률(연속)이 섞인 HPO 에서 이산은 진화로, 연속은 기울기로 나눈다.
- 함정: 초기 개체군 15×차원, 그중 앞부분을 무작위 스캔 상위점으로 교체

