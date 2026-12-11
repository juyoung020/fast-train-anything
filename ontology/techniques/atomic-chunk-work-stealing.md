# 작업 인덱스를 원자 fetch_add(block) 로 덩어리째 가져가는 동적 분배(작업 훔치기), 시작 전후 콜백 (`atomic-chunk-work-stealing`)

- 분류: `thread-sync-reduction`
- 병목: `load-imbalance`, `lock-contention`, `thread-oversubscription`
- 사용 저장소: 2개

다른 이름: mjBatch 전용 풀 — 호출자 포함 nthread, 슬라이스별 alignas(64) 원자 카운터 + 다른 슬라이스 훔치기, 50µs 스핀 후 파킹, 필요한 워커만 깨움(시뮬 수 < 스레드면 나머지는 계속 파킹) / 작업 인덱스를 원자 fetch_add(block) 로 덩어리째 가져가는 동적 분배(작업 훔치기), 시작 전후 콜백

## 사례

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- 근거: [src/batch/batch.cc · class Pool / Pool::Work / struct alignas(64) Counter](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/batch/batch.cc)
- 학습에 쓰는 법: 연속 스텝 호출 사이 깨우기 지연을 짧은 스핀으로 숨기고, 작은 배치는 필요한 스레드만 깨운다.
- 함정: 스핀이 길면 다른 작업과 CPU 경쟁 — 50µs 로 짧게

```
// thread pool of nthread - 1 workers and the caller, which is thread nthread - 1
// wake the parked workers only if the call needs one of them: a call on fewer
// simulations than threads leaves the others parked
static constexpr std::chrono::microseconds kSpin{50};  // spin this long before parking
```

### [kvcache-ai/ktransformers](../../analyses/kvcache-ai__ktransformers.md)

- 근거: [kt-kernel/cpu_backend/worker_pool.cpp · InNumaPool::do_work_stealing_job_async, process_tasks](https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/cpu_backend/worker_pool.cpp)
- 학습에 쓰는 법: 전문가별 토큰 수가 달라 일 양이 고르지 않은 CPU 작업은 정적 분할 대신 원자 카운터로 동적 분배
- 함정: 덩어리(block) 크기가 작으면 원자 경합, 크면 불균형

```
int task_id = curr_.fetch_add(block, std::memory_order_acq_rel);
```

