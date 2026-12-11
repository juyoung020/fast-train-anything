# 미래 자원 지도를 60 s 해상도로 양자화 (`time-resolution-quantization`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SchedMD/slurm](../../analyses/SchedMD__slurm.md)

- 근거: [src/plugins/sched/backfill/backfill.c · BACKFILL_RESOLUTION 60 (최대 3600), bf_resolution](https://github.com/SchedMD/slurm/blob/bcacf8794e2ac4e7d6219ba15550d08f8c017e26/src/plugins/sched/backfill/backfill.c)
- 학습에 쓰는 법: 추정: 이벤트 기반 시뮬·스케줄 탐색에서 시간축을 거칠게 양자화해 상태 수를 줄인다.
- 함정: 해상도를 키우면 빨라지지만 빈칸을 놓친다

