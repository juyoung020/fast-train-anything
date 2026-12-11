# 같은 스텝의 이전 시행 중간값보다 나쁘면 중단(Median/Percentile), 문제 인스턴스 평균 최적화엔 Wilcoxon 부호순위 검정 프루너 (`median-stopping-pruner`)

- 분류: `hyperparameter-optimization`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [optuna/optuna](../../analyses/optuna__optuna.md)

- 근거: [optuna/pruners/_median.py · MedianPruner](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/pruners/_median.py), [optuna/pruners/_wilcoxon.py · WilcoxonPruner](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/pruners/_wilcoxon.py)
- 학습에 쓰는 법: 여러 시드·여러 시나리오 평균이 목표인 RL 평가를, 통계적으로 이미 지는 설정이면 도중에 끊는다.
- 함정: Wilcoxon: 인스턴스 평가 순서를 시행마다 섞어야 앞쪽 인스턴스에 과적합하지 않음(docstring)

