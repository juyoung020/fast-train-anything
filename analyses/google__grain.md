# google/grain 분석

커밋 755f33b89d3138132e11642a4a192fbf587c8f08 · relevance partial

## 개요
JAX 학습용 결정론적·체크포인트 가능 데이터 로더.

## 기법
- **RAM 예산 자동 튜닝 (ram-budget-autotune-workers)**: `prefetch_autotune.py` — 원소 5개 크기 측정, `ram_budget / avg_size` 로 워커·버퍼.
- **공유 메모리 IPC (shm-ipc-zero-copy)**: `process_prefetch.py` 가 `copy_to_shm` 후 이름만 큐로.
- **상태 재개 (checkpointable-loader-state)**: 워커 프로세스까지 set_state 전달.
- **스레드 프리페치 (async-prefetch-overlap)**: 크기·스레드 수 실행 중 변경.

## 출처
- https://github.com/google/grain/blob/755f33b89d3138132e11642a4a192fbf587c8f08/grain/_src/python/dataset/transformations/prefetch_autotune.py
- https://github.com/google/grain/blob/755f33b89d3138132e11642a4a192fbf587c8f08/grain/_src/python/dataset/transformations/process_prefetch.py
- https://github.com/google/grain/blob/755f33b89d3138132e11642a4a192fbf587c8f08/grain/_src/python/dataset/transformations/prefetch.py
