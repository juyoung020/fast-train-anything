# 2차 대리모델 + Kendall τ 검사로 실제 평가 수 줄이기(lq-CMA-ES) (`surrogate-rank-gate`)

- 분류: `surrogate-optimization`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [CMA-ES/pycma](../../analyses/CMA-ES__pycma.md)

- 근거: [cma/fitness_models.py · SurrogatePopulation, SurrogatePopulationSettings](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/fitness_models.py)
- 학습에 쓰는 법: 한 번 평가가 학습 1회인 HPO 에서, 인구 일부만 실제로 학습하고 나머지는 2차 회귀 모델로 순위를 매기되 순위 상관으로 신뢰를 검증한다.
- 함정: 모델 순위와 실제 순위의 τ 가 0.85 미만이면 더 많은 점을 실제로 평가한다 — 대리모델을 믿는 정도를 데이터로 결정

```
tau_truth_threshold = 0.85  # tau between model and ground truth
min_evals_percent = 2  # eval int(1 + min_evals_percent / 100) unconditionally
# the model is linear at first, then diagonal, then full
```

