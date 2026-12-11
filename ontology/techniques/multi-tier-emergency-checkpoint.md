# 자주 저장하는 로컬(호스트 RAM·로컬 디스크) 체크포인트와 드문 영구 저장 체크포인트를 분리, 장애 시 다른 슬라이스 복제본에서 복구 (`multi-tier-emergency-checkpoint`)

- 분류: `postprocessing-reduction`
- 병목: `postprocessing-cost`, `straggler`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: ramdisk 로컬 체크포인트(자주) + GCS 영속(드물게), ramdisk ≈ 2×(파라미터×12B/호스트수) / 자주 저장하는 로컬(호스트 RAM·로컬 디스크) 체크포인트와 드문 영구 저장 체크포인트를 분리, 장애 시 다른 슬라이스 복제본에서 복구

## 사례

### [google/orbax](../../analyses/google__orbax.md)

- 근거: [checkpoint/orbax/checkpoint/experimental/emergency/checkpoint_manager.py · CheckpointManager / LocalCheckpointManager](https://github.com/google/orbax/blob/08d5f342b44e6d1f874a81ad51d34ee349633da4/checkpoint/orbax/checkpoint/experimental/emergency/checkpoint_manager.py), [checkpoint/orbax/checkpoint/experimental/emergency/multi_tier_checkpointing/replicator_checkpoint_manager.py · ReplicatorCheckpointManager](https://github.com/google/orbax/blob/08d5f342b44e6d1f874a81ad51d34ee349633da4/checkpoint/orbax/checkpoint/experimental/emergency/multi_tier_checkpointing/replicator_checkpoint_manager.py)
- 학습에 쓰는 법: 긴 학습은 로컬 고빈도 + 원격 저빈도 2단 체크포인트로 저장 비용과 손실 시간을 함께 줄인다
- 함정: 실험 기능(문서에 승인 없이 사용 금지 경고)

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/checkpointing_solutions/emergency_checkpointing.md · ramdisk sizing](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/checkpointing_solutions/emergency_checkpointing.md)
- 학습에 쓰는 법: 복구 지점을 촘촘히

