# RDB storage wrapper caches by incrementally querying only ids after the last completed id + the set of unfinished ids (`incremental-remote-cache`)

- Category: `data-pipeline`
- Bottleneck: `lock-contention`, `python-overhead`, `serialization`
- Repositories: 1

Also known as: The RDB storage wrapper caches by incrementally fetching only 'after the last finished id + the set of unfinished ids'

## Cases

### [optuna/optuna](../../analyses/optuna__optuna.md)

- Evidence: [optuna/storages/_cached_storage.py · _CachedStorage._read_trials_from_remote_storage](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/_cached_storage.py)
- Use in training: In HPO with many accumulated trials, do not re-read the whole DB on every proposal.
- Pitfalls: last_finished_trial_id is updated only after seeing all trials (comment) - breaking the order drops some
- Pitfalls: get_all_trials deep-copies by default - inside samplers use deepcopy=False to cut latency

```
trials = self._backend._get_trials(study_id, states=None,
    included_trial_ids=study.unfinished_trial_ids,
    trial_id_greater_than=study.last_finished_trial_id)
```

