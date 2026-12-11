# 비동기 연속 반감(ASHA) — 단계(rung) 도달 시 그때까지 완료된 경쟁자 중 상위 1/η 이면 승격, 아니면 즉시 중단(동기 대기 없음) (`async-successive-halving-pruning`)

- 분류: `hyperparameter-optimization`
- 병목: `gpu-idle`, `straggler`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [optuna/optuna](../../analyses/optuna__optuna.md)

- 근거: [optuna/pruners/_successive_halving.py · SuccessiveHalvingPruner.prune](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/pruners/_successive_halving.py)
- 학습에 쓰는 법: 워커가 단계별 동기화를 기다리지 않으므로 GPU 가 놀지 않고, 나쁜 RL 설정은 초기 스텝에서 바로 끊는다.
- 함정: min_resource='auto' 는 첫 완료 시행의 스텝 수로 추정 — 그 전엔 가지치기 안 함
- 함정: NaN 중간값은 즉시 중단
- 함정: trial.report(value, step) 을 학습 루프에서 주기적으로 불러야 동작

```
rung_promotion_step = self._min_resource * (self._reduction_factor ** (self._min_early_stopping_rate + rung))
if step < rung_promotion_step: return False
study._storage.set_trial_system_attr(trial._trial_id, rung_key, value)
competing = _get_competing_values(trials, value, rung_key)
if not _is_trial_promotable_to_next_rung(value, competing, self._reduction_factor, study.direction): return True
```

