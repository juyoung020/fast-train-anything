# 계측 이벤트를 스레드별 토큰의 무잠금 큐 슬롯에 직접 쓰고 tail만 release로 갱신 (`per-thread-lockfree-event-queue`)

- 분류: `thread-sync-reduction`
- 병목: `host-sync`, `lock-contention`, `measurement-error`
- 사용 저장소: 1개

## 사례

### [wolfpld/tracy](../../analyses/wolfpld__tracy.md)

- 근거: [public/client/TracyProfiler.hpp · TracyLfqPrepare, TracyLfqCommit](https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyProfiler.hpp), [public/client/TracyScoped.hpp · ScopedZone::ScopedZone](https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyScoped.hpp), [public/client/tracy_concurrentqueue.h · moodycamel::ConcurrentQueue](https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/tracy_concurrentqueue.h)
- 학습에 쓰는 법: 다중 스레드 환경 시뮬·리플레이 버퍼 계측에서 락 없는 기록으로 관측 영향 최소
- 함정: 파이버 사용 시엔 전역 직렬 큐(QueueSerial, 락)로 바뀌어 비용 증가
- 함정: 서버 미연결이면 m_active=false로 존 자체를 건너뜀(온디맨드 모드)

```
auto __token = tracy::GetToken();
auto& __tail = __token->get_tail_index();
auto item = __token->enqueue_begin( __magic );
tracy::MemWrite( &item->hdr.type, _type )
...
__tail.store( __magic + 1, std::memory_order_release )
```

