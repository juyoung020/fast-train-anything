# 대리 신경망 위에서 여러 세대를 먼저 진화시킨 뒤 실제 평가는 한 번만(NSGA-III ML) (`surrogate-inner-generations`)

- 분류: `surrogate-optimization`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/GlennOPT](../../analyses/nasa__GlennOPT.md)

- 근거: [glennopt/optimizers/nsga3_ml.py · NSGA3_ML.optimize_from_population](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/optimizers/nsga3_ml.py), [glennopt/optimizers/nsga3_ml.py · NSGA3_ML.train](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/optimizers/nsga3_ml.py)
- 학습에 쓰는 법: 비싼 시뮬 기반 HPO·설계 탐색에서 대리모델로 ml_evals 세대를 미리 돌리고 실제 평가는 세대당 1회만.
- 함정: 세대마다 모델을 처음부터 다시 학습(retrain=False) — 데이터가 커질수록 학습 비용 증가
- 함정: 대리모델 예측과 실제 평가 사이 MSE를 history.csv에 기록해 대리모델 신뢰도를 감시

```
train_loss, test_loss = self.train(copy.deepcopy(all_individuals), False)
for _ in range(self.ml_evals): # perform nsga evaluations on the ML Model
    newIndividuals = self.__crossover_mutate__(individuals)
    newIndividuals = evaluation_func(newIndividuals,self.model,...)
    individuals,... = sort_and_select_population(newIndividuals,ref_points, self.pop_size)
self.evaluate_population(individuals,pop)
mse = compute_mse(individuals,newIndividuals)
```

