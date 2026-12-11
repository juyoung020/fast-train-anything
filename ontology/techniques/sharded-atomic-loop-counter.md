# 병렬 루프 반복을 캐시 라인 정렬 샤드(최대 8개) 카운터로 나누고 작업자는 홈 샤드에서 fetch_add 로 블록을 가져가다 소진되면 다음 샤드로 (`sharded-atomic-loop-counter`)

- 분류: `thread-sync-reduction`
- 병목: `cache-miss`, `load-imbalance`, `lock-contention`
- 사용 저장소: 1개

## 사례

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- 근거: [onnxruntime/core/common/threadpool.cc · LoopCounterShard / LoopCounter::ClaimIterations / GetHomeShard](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/common/threadpool.cc)
- 학습에 쓰는 법: CPU 환경 N개를 스레드로 나눌 때 전역 원자 카운터 하나 대신 샤드 카운터 + 홈 샤드로 경합과 거짓 공유 제거
- 함정: 홈 샤드를 작업자 id 로 고정 — 연속 루프에서 같은 반복을 같은 스레드가 맡아 캐시 지역성(GRU 같은 짧은 루프 연속)
- 함정: fetch_add 가 끝을 넘을 수 있으므로 claim 후 _end 와 다시 비교

```
struct alignas(CACHE_LINE_BYTES) LoopCounterShard {
  ::std::atomic<uint64_t> _next{0};
  uint64_t _end{0};
};
uint64_t temp_start = _shards[my_shard]._next.fetch_add(block_size);
// Work in the current shard is exhausted, move to the next shard
```

