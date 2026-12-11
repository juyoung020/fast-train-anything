# 작업을 워커별 연속 구간으로 나누고(L2 친화), 슬롯을 64바이트 정렬해 거짓 공유 제거, 끝나면 링 순서로 남의 구간 훔치기 (`cacheline-aligned-work-slots`)

- 분류: `cpu-parallel`
- 병목: `cache-miss`, `load-imbalance`, `lock-contention`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- 근거: [src/engine/engine_thread.cc · WorkerSlot / RunTasks](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/engine/engine_thread.cc)
- 학습에 쓰는 법: CPU 벡터 환경 워커 풀을 락 없는 구간 분배 + 스틸링으로
- 함정: ndone_·signal_ 도 각각 alignas(64) — 빠뜨리면 카운터끼리 거짓 공유

```
struct alignas(64) WorkerSlot { std::atomic<int> cursor{0}; std::atomic<int> end{0}; };
static_assert(sizeof(WorkerSlot) == 64, "WorkerSlot must be one cache line");
WorkerSlot& slot = slots_[(threadId + d) % nworker];
int taskId = slot.cursor.fetch_add(1, std::memory_order_relaxed);
```

