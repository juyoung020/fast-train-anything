# 높은 우선순위 작업의 예약 시작을 늦추지 않는 범위에서 짧은 작업을 빈칸에 채우기 (`backfill-scheduling`)

- 분류: `scheduling-batching`
- 병목: `load-imbalance`, `straggler`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SchedMD/slurm](../../analyses/SchedMD__slurm.md)

- 근거: [src/plugins/sched/backfill/backfill.c · _add_reservation, node_space_map_t, _try_sched](https://github.com/SchedMD/slurm/blob/bcacf8794e2ac4e7d6219ba15550d08f8c017e26/src/plugins/sched/backfill/backfill.c)
- 학습에 쓰는 법: GPU 클러스터에서 HPO·시드 스윕을 돌릴 때 짧은 시험 학습에 정확한 --time 을 주면 큰 학습 사이 빈 노드를 채워 대기 시간이 준다.
- 함정: 작업 시간 제한(time limit)이 정확할수록 백필이 잘 된다 — 과대 신고하면 빈칸에 못 들어감(추정)

