# google/orbax 분석

커밋 08d5f342b44e6d1f874a81ad51d34ee349633da4 · relevance partial

## 기법 (후처리 줄이기)
- **비동기 체크포인트 (async-checkpoint-staging)**: 백그라운드 스레드가 커밋 future 대기, 원자적 커밋.
- **replica-parallel 저장 (replica-parallel-save)**: 복제 수로 나누어떨어지는 첫 축으로 잘라 복제본마다 1/R 저장. 작은 조각은 폴백.
- **다계층 긴급 체크포인트 (multi-tier-emergency-checkpoint)**: 로컬 고빈도 + 영구 저빈도(실험).

## 출처
- https://github.com/google/orbax/blob/08d5f342b44e6d1f874a81ad51d34ee349633da4/checkpoint/orbax/checkpoint/v0/_src/serialization/replica_slices.py
- https://github.com/google/orbax/blob/08d5f342b44e6d1f874a81ad51d34ee349633da4/checkpoint/orbax/checkpoint/v0/_src/checkpointers/async_checkpointer.py
- https://github.com/google/orbax/blob/08d5f342b44e6d1f874a81ad51d34ee349633da4/checkpoint/orbax/checkpoint/experimental/emergency/checkpoint_manager.py
