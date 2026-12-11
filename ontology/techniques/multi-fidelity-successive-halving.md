# 연속 반감(SH)·Hyperband로 적은 예산에서 대부분 탈락 (`multi-fidelity-successive-halving`)

- 분류: `hyperparameter-optimization`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- 근거: [smac/intensifier/successive_halving.py · SuccessiveHalving._compute_configs_and_budgets_for_stages](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/intensifier/successive_halving.py), [smac/intensifier/hyperband.py · Hyperband](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/intensifier/hyperband.py)
- 학습에 쓰는 법: RL/ML 하이퍼파라미터 탐색에서 budget=학습 스텝 수로 두고 eta=3 이면 매 단계 1/3만 다음 예산으로 올려 전체 학습량을 크게 줄인다.
- 함정: budget 는 에폭·스텝 수 등 사용자가 정의. 짧은 예산 순위가 긴 예산 순위와 상관이 낮으면(늦게 피는 설정) 좋은 설정을 일찍 버린다
- 함정: 예산 사용 시 시드는 1개만 지원(ValueError)
- 함정: incumbent_selection 기본 highest_observed_budget — 낮은 예산 최고점을 정답으로 착각하지 않도록 선택

```
max_iter = int(np.floor(np.log(max_budget / min_budget) / np.log(eta)))
n_initial_challengers = math.ceil((eta**max_iter) * (s_max + 1) / (max_iter + 1))
n_configs_ = np.floor(n_initial_challengers * np.power(eta, -np.linspace(0, max_iter, max_iter + 1)))
budgets = (max_budget * np.power(eta, -np.linspace(max_iter, 0, max_iter + 1))).tolist()
```

