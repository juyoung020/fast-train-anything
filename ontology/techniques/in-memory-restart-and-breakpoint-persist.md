# 학습 프로세스 장애 시 에이전트가 공유 메모리 체크포인트를 긴급 영속화, 재시작 프로세스는 디스크 대신 메모리에서 적재 (`in-memory-restart-and-breakpoint-persist`)

- 분류: `data-pipeline`
- 병목: `straggler`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [intelligent-machine-learning/dlrover](../../analyses/intelligent-machine-learning__dlrover.md)

- 근거: [docs/blogs/flash_checkpoint.md · Persist at Break Point and In-Memory Recovery](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/docs/blogs/flash_checkpoint.md), [dlrover/trainer/torch/flash_checkpoint/engine.py · get_state_dict_from_memory](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/dlrover/trainer/torch/flash_checkpoint/engine.py)
- 효과: claim: 수천 GPU 실제 장애의 약 75% 가 프로세스 재시작만으로 복구(NCCL 이상·네트워크 지터); source: docs/blogs/flash_checkpoint.md; conditions: Ant 내부 학습
- 학습에 쓰는 법: 프로세스만 죽는 흔한 장애에서 원격 저장소 읽기 없이 수 초 재개.
- 함정: 하드웨어 고장 노드는 메모리도 잃음 — 노드 간 복제본 필요

