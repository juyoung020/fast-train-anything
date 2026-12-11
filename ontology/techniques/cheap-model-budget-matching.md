# 예산에 맞춰 대리모델 종류 선택(작은 예산=RBF, 비싼 평가=Kriging) (`cheap-model-budget-matching`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 목적 비용에 맞춘 알고리즘 선택(싼 목적=랜덤/언덕, 비싼 목적=SMBO, 반복 많으면 숲) / 예산에 맞춰 대리모델 종류 선택(작은 예산=RBF, 비싼 평가=Kriging)

## 사례

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- 근거: [docs/source/troubleshooting/performance.rst · Choose a Faster Algorithm / Scale SMBO for Many Iterations](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/docs/source/troubleshooting/performance.rst)
- 학습에 쓰는 법: HPO 에서 시도 1회 비용 < 최적화기 오버헤드면 단순 탐색, 반대면 SMBO; 시도 수 100+ 면 GP 대신 트리 대리모델.

```
5. BayesianOptimizer - High overhead (GP training is O(n³))
For cheap objective functions (< 0.01s), use simple algorithms
For 100+ iterations ... ForestOptimizer ... Scales better than Bayesian
```

### [the-dual-space/pysamoo](../../analyses/the-dual-space__pysamoo.md)

- 근거: [docs/PERFORMANCE.md · 4. Speed-up levers](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/docs/PERFORMANCE.md)
- 효과: claim: RBF 가 Kriging 보다 약 6배(PERFORMANCE.md)~15배(BENCHMARKING.md) 빠름; source: docs/BENCHMARKING.md; conditions: ZDT1 200 evals
- 학습에 쓰는 법: 진짜 평가 1회 비용과 대리모델 적합 비용을 비교해 대리모델 복잡도를 고른다.
- 함정: 정확도 손실(IGD 0.04→0.28)

```
Rule of thumb: match the surrogate to the budget. Tiny budgets → RBF or a single Kriging
config.
```

