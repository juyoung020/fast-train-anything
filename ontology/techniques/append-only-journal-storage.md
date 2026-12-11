# 저널(추가 전용 로그) 저장소 — 쓰기 append 에만 파일 락(symlink/O_EXCL), 읽기는 락 없이 크기 스냅숏+줄 오프셋 캐시로 증분 재생 (`append-only-journal-storage`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `serialization`
- 사용 저장소: 1개

## 사례

### [optuna/optuna](../../analyses/optuna__optuna.md)

- 근거: [optuna/storages/journal/_file.py · JournalFileBackend.read_logs](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/journal/_file.py), [optuna/storages/journal/_file.py · JournalFileSymlinkLock.acquire](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/journal/_file.py), [optuna/storages/journal/_storage.py · JournalStorage._sync_with_backend](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/journal/_storage.py)
- 학습에 쓰는 법: 여러 노드 학습 워커가 공유 파일시스템 하나로 HPO 상태를 공유할 때 DB 서버 없이 락 경합을 append 순간으로 줄인다.
- 함정: NFS 에서 SQLite fcntl 락이 안 될 때의 대안 — 대신 고동시성(수백 워커)은 비권장
- 함정: 끝이 개행으로 안 끝난 줄(쓰는 중)은 건너뛰고 다음 동기화에 읽음
- 함정: 락 유예(grace_period 30s) 넘으면 강제 해제 — 죽은 프로세스 락 회수
- 함정: 주기적으로 메모리 스냅숏(pickle) 저장해 재생 시간 단축

```
remaining_log_size = os.stat(self._file_path).st_size   # 다른 프로세스가 쓰는 중에도 읽기
if log_number_from in self._log_number_offset: f.seek(self._log_number_offset[log_number_from])
with get_lock_file(self._lock):
    f.write(what_to_write.encode("utf-8")); f.flush(); os.fsync(f.fileno())
```

