# optuna/optuna

## Overview
A define-by-run HPO framework. From the viewpoint of training speedup, its value lies in the mechanisms that "reduce the number of training trials and the length per trial": TPE and GP samplers, asynchronous pruners (ASHA, Median, Wilcoxon), parallel workers with shared storage, and the reduction of lock and lookup cost in storage.

## Speed claims
No quantitative claims in the repository.

## Techniques
### 1. TPE (tpe-density-ratio-sampling) + constant liar (constant-liar-batch)
γ(n)=min(⌈0.1n⌉,25) are taken as the 'good' set, 24 candidates are sampled from l(x) → pick the maximum l/g. Running trials are treated as having bad values (on by default).

### 2. ASHA (async-successive-halving-pruning)
```python
rung_promotion_step = min_resource * (reduction_factor ** (min_early_stopping_rate + rung))
if step < rung_promotion_step: return False
competing = _get_competing_values(trials, value, rung_key)
if not _is_trial_promotable_to_next_rung(value, competing, reduction_factor, direction): return True
```
It does not wait for all trials at each stage (asynchronous), so workers never idle. η default 4.

### 3. Median / Wilcoxon pruners (median-stopping-pruner)

### 4. Parallel execution (async-parallel-trial-workers)
ThreadPoolExecutor + wait(FIRST_COMPLETED). Beware of the GIL.

### 5. Storage: fewer locks and synchronizations (incremental-remote-cache, append-only-journal-storage, heartbeat-zombie-trial-recovery)
- _CachedStorage: `trial_id_greater_than=last_finished_trial_id` + incremental lookup of only unfinished ids.
- JournalFileBackend: reads are lockless up to the `st_size` snapshot, seeking with a line-number→byte-offset cache. Only writes take the symlink/O_EXCL lock + fsync. Forced release after a 30-second grace period. The snapshot pickle shortens replay.
- A heartbeat thread marks zombie trials as FAIL.

## Use in training
In an RL training loop, periodically do `trial.report(eval_return, step)` + `trial.should_prune()` → stop bad configurations early with ASHA. For multiple nodes, share one JournalStorage file.

## Sources
- https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/samplers/_tpe/sampler.py
- https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/pruners/_successive_halving.py
- https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/study/_optimize.py
- https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/_cached_storage.py
- https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/journal/_file.py
- https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/journal/_storage.py
