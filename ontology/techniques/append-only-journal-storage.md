# Journal (append-only log) storage: file lock (symlink/O_EXCL) only on append, lock-free reads replay incrementally via size snapshot + line offset cache (`append-only-journal-storage`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `serialization`
- Repositories: 1

Also known as: Journal (append-only log) storage - a file lock (symlink/O_EXCL) only on write appends, reads without locks via a size snapshot + line-offset cache for incremental replay

## Cases

### [optuna/optuna](../../analyses/optuna__optuna.md)

- Evidence: [optuna/storages/journal/_file.py · JournalFileBackend.read_logs](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/journal/_file.py), [optuna/storages/journal/_file.py · JournalFileSymlinkLock.acquire](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/journal/_file.py), [optuna/storages/journal/_storage.py · JournalStorage._sync_with_backend](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/storages/journal/_storage.py)
- Use in training: When training workers on several nodes share HPO state through one shared filesystem, cut lock contention to the instant of the append without a DB server.
- Pitfalls: An alternative when the SQLite fcntl lock does not work on NFS - but high concurrency (hundreds of workers) is not recommended
- Pitfalls: A line not ending in a newline (being written) is skipped and read at the next sync
- Pitfalls: Beyond the lock grace period (grace_period 30s) it is force-released - reclaiming a dead process's lock
- Pitfalls: Periodically save a memory snapshot (pickle) to shorten replay time

```
remaining_log_size = os.stat(self._file_path).st_size   # read even while another process is writing
if log_number_from in self._log_number_offset: f.seek(self._log_number_offset[log_number_from])
with get_lock_file(self._lock):
    f.write(what_to_write.encode("utf-8")); f.flush(); os.fsync(f.fileno())
```

