# 랭크 간 스케줄 결과를 /dev/shm 2의 거듭제곱 링버퍼 + 랭크별 lock-free atomic 커서(release/acquire)로 브로드캐스트 (`lock-free-shm-broadcast-ring`)

- 분류: `thread-sync-reduction`
- 병목: `host-sync`, `lock-contention`, `serialization`
- 사용 저장소: 1개

다른 이름: 랭크 간 스케줄 결과를 /dev/shm 2의 거듭제곱 링버퍼 + 랭크별 lock-free atomic 커서(release/acquire)로 브로드캐스트, 대기는 pause/yield 스핀

## 사례

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- 근거: [csrc/shm_broadcast.cpp · ShmBroadcast](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/csrc/shm_broadcast.cpp)
- 학습에 쓰는 법: 다중 프로세스 학습/롤아웃에서 매 스텝 메타데이터 전달을 파이프·큐 대신 공유메모리 링으로.
- 함정: 링이 가득 차면 가장 느린 reader 를 기다림.

```
static_assert(std::atomic<size_t>::is_always_lock_free, ...);
store_head(0, written, std::memory_order_release);
const size_t written = load_head(0, std::memory_order_acquire);
```

