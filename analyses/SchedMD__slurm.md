# SchedMD/slurm

## 개요
HPC 작업 스케줄러(C). 학습 루프와 무관하지만 클러스터 학습·스윕의 대기 시간에 직접 영향. `src/plugins/sched/backfill/backfill.c`(5.3k 줄)만 정독.

## 속도 주장
없음.

## 기법
1. **백필** — `_add_reservation`·`node_space_map_t`: 우선순위 작업의 예약 시작을 지키며 짧은 작업을 빈칸에. 학습 활용: 시험 학습에 정확한 `--time`.
2. **시간 해상도 양자화** — `BACKFILL_RESOLUTION 60`(최대 3600 s).
3. **탐색 예산** — `DEF_BF_MAX_JOB_TEST 500`, `bf_max_time`, `bf_continue`.
4. **락 양보** — `_yield_locks`, 2 s 마다 0.5 s 양보, 이후 작업 변경 재검사.
5. 노드 집합은 비트맵(`bitstr_t`)으로 교집합 연산.

## 검증·측정
- 이 파일 범위에선 확인 못함(추정: testsuite).

## 반면교사
- 해당 없음.

## 출처
- https://github.com/SchedMD/slurm/blob/bcacf8794e2ac4e7d6219ba15550d08f8c017e26/src/plugins/sched/backfill/backfill.c
