# 환경 워커가 독립 진행하고 추론 서버가 준비된 요청을 min/max/timeout 으로 배치 (`async-batched-collector`)

- 분류: `async-pipelining`
- 병목: `load-imbalance`, `low-occupancy`, `straggler`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/rl](../../analyses/pytorch__rl.md)

- 근거: [torchrl/collectors/_async_batched.py · AsyncBatchedCollector](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/collectors/_async_batched.py), [benchmarks/ASYNC_BENCHMARKS.md · async-queue / async-shm / async-process-slots](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/benchmarks/ASYNC_BENCHMARKS.md)
- 학습에 쓰는 법: 리셋 시간이 들쭉날쭉한 환경은 동기 배치 대신 비동기 추론 서버로 GPU 배치를 채운다.
- 함정: 동기 ParallelEnv 는 가장 느린 환경(느린 리셋)에 전체가 막힌다 - 비동기는 장벽 제거
- 함정: DreamerV3 예제에서 스레드 백엔드가 탐색 컨텍스트를 섞는 버그로 요청당 배치 1 로 제한(문서)

```
Async batching | min 1, max environment count, timeout 1 ms
The slow-reset workload has 16-step episodes and adds 200 ms to environment zero's reset.
This exposes barriers without artificially delaying every stream.
```

