# RDB 저장소 래퍼가 '마지막 완료 id 이후 + 미완료 id 집합'만 증분 조회해 캐시 (`incremental-remote-cache`)

- 분류: `data-pipeline`
- 병목: `lock-contention`, `python-overhead`, `serialization`
- 사용 저장소: 1개

## 사례

### [optuna/optuna](../../analyses/optuna__optuna.md)

- 근거: [optuna/storages/_cached_storage.py · _CachedStorage._read_trials_from_remote_storage](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/_cached_storage.py)
- 학습에 쓰는 법: 많은 시행이 쌓인 HPO 에서 매 제안마다 DB 전체를 다시 읽지 않는다.
- 함정: last_finished_trial_id 는 모든 시행을 본 뒤에만 갱신(주석) — 순서 어기면 누락
- 함정: get_all_trials 는 기본 deepcopy — 샘플러 내부는 deepcopy=False 로 지연시간 절감

```
trials = self._backend._get_trials(study_id, states=None,
    included_trial_ids=study.unfinished_trial_ids,
    trial_id_greater_than=study.last_finished_trial_id)
```

