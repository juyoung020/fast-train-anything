# pytorch/rl (TorchRL)

## 개요
TensorDict 기반 PyTorch RL 라이브러리. 환경 병렬화·수집기·리플레이·손실 함수 전 구간에 성능 장치가 있고, 비동기 수집 벤치를 머지마다 돌려 추세를 공개한다. relevance: core.

## 속도 주장
수치 발표는 대시보드(외부)에만 있고 저장소 문서에는 측정 조건만 있음 → speed_claims 비움.

## 기법
### 1. 공유메모리 ParallelEnv (async-subprocess-vecenv-shared-memory)
`torchrl/envs/batched_envs.py`: 워커별 shared TensorDict, `consolidate` 로 단일 버퍼 전송.

### 2. 비동기 배치 수집기 (async-batched-collector, 신규)
`collectors/_async_batched.py`: 환경 워커 독립 진행 + 추론 배치(min 1 / max N / timeout 1 ms). 느린 리셋이 전체를 막지 않음.

### 3. 전이 묶음 전송 (transition-chunk-transfer, 신규)
`ASYNC_BENCHMARKS.md` async-process-slots-chunked: 메시지당 64 전이.

### 4. 정책 compile / CUDA Graph (cuda-graph-capture)
`collectors/_single.py` `compile_policy`, `cudagraph_policy` → `CudaGraphModule`.

### 5. conv1d GAE (conv1d-discounted-return, 신규)
```python
td0 = reward + not_terminated * gamma * next_state_value - state_value
td0_flat, mask = _split_and_pad_sequence(td0, num_per_traj, return_mask=True)
gammalmbdas = _geom_series_like(td0_flat[0], gammalmbda, thr=thr)
advantage = _custom_conv1d(td0_flat.unsqueeze(1), gammalmbdas)
```
- 에피소드 경계에서 분할·패딩해 오염 방지, 필터는 1e-7 이하에서 절단.

### 6. 리플레이: 프리페치·memmap·네이티브 세그먼트 트리
`replay_buffers/base.py` prefetch(ThreadPoolExecutor), `storages/tensor.py` MemoryMappedTensor, `samplers/prioritized.py` C++/CUDA SumSegmentTree.

### 7. 지속 벤치 (ci-perf-gate)
- 셋업·그래프 캡처·워밍업 제외, 라운드별 정확한 전이 예산 확인, "없음을 0 이나 가속으로 보고하지 않음", 기능별 고정 시리즈 + 통합 곡선 분리.

## 반면교사
- 동기 배치 장벽(slow-reset 시리즈).

## 출처
- https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/benchmarks/ASYNC_BENCHMARKS.md
- https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/objectives/value/functional.py
- https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/objectives/value/utils.py
- https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/envs/batched_envs.py
- https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/collectors/_single.py
- https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/data/replay_buffers/replay_buffers/base.py
