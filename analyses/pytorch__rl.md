# pytorch/rl (TorchRL) — PyTorch 공식 RL 라이브러리

## 개요
TensorDict 기반 환경·수집기·리플레이·손실. 고속화 포인트는 ParallelEnv 동기화, GPU 세그먼트 트리, 벡터화 GAE.

## 기법
1. **shm-flag-spin-wait** — [batched_envs.py](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/envs/batched_envs.py) `_wait_for_workers`: `mp.RawArray("b")` 완료 플래그를 스핀 폴링, 65536회마다 타임아웃·생존 확인. 주석: "Eliminates futex syscalls from mp.Event on the critical path".
2. **thread-oversubscription-guard** — 부모 torch 스레드 = 전체 − 워커 수, 워커는 num_sub_threads.
3. **shared-memory-index-passing** — 공유 TensorDict 버퍼 + 파이프는 명령만.
4. **conv1d-gae** — [functional.py](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/objectives/value/functional.py) `_fast_vec_gae`: 궤적 분할·패딩 후 γλ 기하 필터 conv1d.
5. **gpu-segment-tree-per** — [cuda_segment_tree.cu](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/csrc/cuda_segment_tree.cu): 하한 탐색 질의당 스레드. 단, 리프 설정은 단일 스레드, 갱신은 트리 전체 레벨별 재계산(반면교사 후보).

## 출처
- https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/envs/batched_envs.py
- https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/objectives/value/functional.py
- https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/objectives/value/utils.py
- https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/csrc/cuda_segment_tree.cu
