# 모델 비용·상관으로 충실도별 표본 수를 최적 배분(MFMC 닫힌 꼴) (`multifidelity-sample-allocation`)

- 분류: `problem-structure`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/MXMCPy](../../analyses/nasa__MXMCPy.md)

- 근거: [mxmc/optimizers/mfmc.py · MFMC._calculate_sample_ratios, _model_indices_are_consistent](https://github.com/nasa/MXMCPy/blob/5b5d0d74106f8701d951d00aa64a8b06d0dc8666/mxmc/optimizers/mfmc.py)
- 학습에 쓰는 법: 정책 평가·보상 기대값을 정밀 시뮬(비쌈)과 빠른 근사 시뮬(쌈)으로 함께 추정해 같은 예산에서 분산을 줄인다(제어 변량).
- 함정: 상관 순서와 비용 비율 조건을 못 맞추면 InconsistentModelError — model_selection 으로 부분집합 탐색
- 함정: 공분산은 파일럿 표본으로 추정해야 하며 그 비용도 예산

```
sample_ratios = np.sqrt(self._ordered_cost[0]
                        * (self._ordered_agg_corr[1:-1] ** 2 - self._ordered_agg_corr[2:] ** 2)
                        / (self._ordered_cost[1:] * (1 - self._ordered_agg_corr[1] ** 2)))
```

