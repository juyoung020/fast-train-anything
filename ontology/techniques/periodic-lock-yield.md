# 긴 탐색 중 2 s 마다 전역 락을 내려 RPC 처리 (`periodic-lock-yield`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [SchedMD/slurm](../../analyses/SchedMD__slurm.md)

- 근거: [src/plugins/sched/backfill/backfill.c · _yield_locks, YIELD_INTERVAL 2000000, YIELD_SLEEP 500000](https://github.com/SchedMD/slurm/blob/bcacf8794e2ac4e7d6219ba15550d08f8c017e26/src/plugins/sched/backfill/backfill.c)
- 학습에 쓰는 법: 비동기 수집기·학습자 공유 상태를 오래 잠그는 작업은 주기적으로 락을 풀어 다른 스레드가 굶지 않게 한다.
- 함정: 양보 사이 작업 상태가 바뀔 수 있어 job_updated 재검사 필요

