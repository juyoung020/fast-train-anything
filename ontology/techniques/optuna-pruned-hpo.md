# Optuna TPE(multivariate) + Median/SuccessiveHalving 가지치기, 학습 중 주기 평가로 나쁜 시도 조기 중단 (`optuna-pruned-hpo`)

- 분류: `hyperparameter-optimization`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [DLR-RM/rl-baselines3-zoo](../../analyses/DLR-RM__rl-baselines3-zoo.md)

- 근거: [rl_zoo3/exp_manager.py · _create_sampler / _create_pruner / objective](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/exp_manager.py), [rl_zoo3/callbacks.py · TrialEvalCallback](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/callbacks.py)
- 학습에 쓰는 법: RL 하이퍼파라미터 탐색에서 학습 곡선 중간 평가로 하위 시도를 끊어 같은 예산에 더 많은 설정을 본다.
- 함정: Median 가지치기는 n_evaluations 의 1/3 까지는 끔(n_warmup_steps) — 초반이 느린 설정이 잘리는 것 방지
- 함정: 보고 값이 최근 평균 보상(최고값 아님, 코드 주석에 고민 흔적)

```
sampler = TPESampler(n_startup_trials=self.n_startup_trials, seed=self.seed, multivariate=True)
pruner = SuccessiveHalvingPruner(min_resource=1, reduction_factor=4, min_early_stopping_rate=0)
pruner = MedianPruner(n_startup_trials=self.n_startup_trials, n_warmup_steps=self.n_evaluations // 3)
...
self.trial.report(self.last_mean_reward, self.eval_idx)
if self.trial.should_prune(): ...
```

