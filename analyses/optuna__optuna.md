# optuna/optuna

## 개요
define-by-run HPO 프레임워크. 학습 고속화 관점에서 가치는 "학습 시행 수와 시행당 길이를 줄이는" 장치: TPE·GP 샘플러, 비동기 프루너(ASHA·Median·Wilcoxon), 병렬 워커와 공유 저장소, 그리고 저장소의 락·조회 비용 절감.

## 속도 주장
저장소 내 정량 주장 없음.

## 기법
### 1. TPE (tpe-density-ratio-sampling) + constant liar (constant-liar-batch)
γ(n)=min(⌈0.1n⌉,25) 개를 '좋은' 집합으로, l(x) 에서 24 후보 샘플 → l/g 최대 선택. 실행 중 시행은 나쁜 값으로 간주(기본 on).

### 2. ASHA (async-successive-halving-pruning)
```python
rung_promotion_step = min_resource * (reduction_factor ** (min_early_stopping_rate + rung))
if step < rung_promotion_step: return False
competing = _get_competing_values(trials, value, rung_key)
if not _is_trial_promotable_to_next_rung(value, competing, reduction_factor, direction): return True
```
단계마다 모든 시행을 기다리지 않아(비동기) 워커 유휴가 없다. η 기본 4.

### 3. Median / Wilcoxon 프루너 (median-stopping-pruner)

### 4. 병렬 실행 (async-parallel-trial-workers)
ThreadPoolExecutor + wait(FIRST_COMPLETED). GIL 주의.

### 5. 저장소 — 락·동기화 줄이기 (incremental-remote-cache, append-only-journal-storage, heartbeat-zombie-trial-recovery)
- _CachedStorage: `trial_id_greater_than=last_finished_trial_id` + 미완료 id 만 증분 조회.
- JournalFileBackend: 읽기는 락 없이 `st_size` 스냅숏까지만, 줄 번호→바이트 오프셋 캐시로 seek. 쓰기만 symlink/O_EXCL 락 + fsync. 30초 유예 후 강제 해제. 스냅숏 pickle 로 재생 단축.
- heartbeat 스레드로 좀비 시행 FAIL 처리.

## 학습에 쓰는 법
RL 학습 루프에서 주기적으로 `trial.report(eval_return, step)` + `trial.should_prune()` → ASHA 로 나쁜 설정 조기 중단. 다중 노드는 JournalStorage 파일 하나 공유.

## 출처
- https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/samplers/_tpe/sampler.py
- https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/pruners/_successive_halving.py
- https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/study/_optimize.py
- https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/_cached_storage.py
- https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/journal/_file.py
- https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/journal/_storage.py
