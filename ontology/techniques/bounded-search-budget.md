# 한 주기 검사 작업 수·시간 상한(bf_max_job_test=500, bf_max_time) (`bounded-search-budget`)

- 분류: `convergence-control`
- 병목: `algorithmic-complexity`, `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SchedMD/slurm](../../analyses/SchedMD__slurm.md)

- 근거: [src/plugins/sched/backfill/backfill.c · DEF_BF_MAX_JOB_TEST 500, bf_max_time, bf_continue](https://github.com/SchedMD/slurm/blob/bcacf8794e2ac4e7d6219ba15550d08f8c017e26/src/plugins/sched/backfill/backfill.c)
- 학습에 쓰는 법: 학습 루프 안 부가 탐색(계획·검색)은 주기당 예산을 고정해 꼬리 지연을 막는다.

