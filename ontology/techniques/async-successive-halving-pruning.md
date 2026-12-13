# Asynchronous successive halving (ASHA): on reaching a rung, promote if in top 1/η of competitors finished so far, else stop immediately (no sync wait) (`async-successive-halving-pruning`)

- Category: `hyperparameter-optimization`
- Bottleneck: `gpu-idle`, `straggler`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Asynchronous successive halving (ASHA) - on reaching a rung, promote if in the top 1/eta of the competitors completed so far, else stop immediately (no synchronous waiting)

## Cases

### [optuna/optuna](../../analyses/optuna__optuna.md)

- Evidence: [optuna/pruners/_successive_halving.py · SuccessiveHalvingPruner.prune](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/pruners/_successive_halving.py)
- Use in training: Workers do not wait for per-stage synchronization so the GPU does not idle, and bad RL settings are cut right at early steps.
- Pitfalls: min_resource='auto' is estimated from the step count of the first completed trial - no pruning before that
- Pitfalls: A NaN intermediate value stops immediately
- Pitfalls: trial.report(value, step) must be called periodically in the training loop for it to work

```
rung_promotion_step = self._min_resource * (self._reduction_factor ** (self._min_early_stopping_rate + rung))
if step < rung_promotion_step: return False
study._storage.set_trial_system_attr(trial._trial_id, rung_key, value)
competing = _get_competing_values(trials, value, rung_key)
if not _is_trial_promotable_to_next_rung(value, competing, self._reduction_factor, study.direction): return True
```

