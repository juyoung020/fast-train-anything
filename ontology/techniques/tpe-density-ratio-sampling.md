# hyperopt TPE 로 탐색기 하이퍼파라미터 자체를 튜닝하는 스크립트 (`tpe-density-ratio-sampling`)

- 분류: `hyperparameter-optimization`
- 병목: `developer-time`, `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: TPE — 상위 γ 비율(10%, 최대 25개) 좋은/나쁜 시행으로 두 Parzen 밀도를 세우고 l(x)/g(x) 최대 후보(24개 중) 선택 / hyperopt TPE 로 탐색기 하이퍼파라미터 자체를 튜닝하는 스크립트

## 사례

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- 근거: [benchmarks/hyperparamopt.py · fmin(..., algo=tpe.suggest)](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/benchmarks/hyperparamopt.py), [benchmarks/space.py · space](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/benchmarks/space.py)
- 학습에 쓰는 법: 탐색 알고리즘의 기본값을 벤치 문제 묶음에 대해 TPE 로 정한다.

### [optuna/optuna](../../analyses/optuna__optuna.md)

- 근거: [optuna/samplers/_tpe/sampler.py · default_gamma](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/samplers/_tpe/sampler.py), [optuna/samplers/_tpe/sampler.py · TPESampler._sample](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/samplers/_tpe/sampler.py)
- 학습에 쓰는 법: 평가 1회가 RL 학습 1회처럼 비쌀 때 수십 회 안에 좋은 lr·엔트로피 계수 등을 찾는다.
- 함정: n_startup_trials(10) 동안은 무작위 — 예산이 아주 작으면 TPE 이득이 없음
- 함정: 기본 multivariate 동작(다변량 TPE) — 조건부 탐색공간은 group=True
- 함정: default_weights: 25개 넘는 오래된 시행은 가중치를 선형으로 낮춤(최근 우대)

```
def default_gamma(x: int) -> int:
    return min(math.ceil(0.1 * x), 25)
samples_below = mpe_below.sample(self._rng.rng, self._n_ei_candidates)
acq_func_vals = self._compute_acquisition_func(samples_below, mpe_below, mpe_above)
```

