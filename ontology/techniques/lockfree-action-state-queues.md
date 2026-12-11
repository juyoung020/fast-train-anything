# 원자 포인터 링 버퍼 + 경량 세마포어 행동 큐, 슬롯 원자 오프셋 상태 버퍼 (`lockfree-action-state-queues`)

- 분류: `cpu-parallel`
- 병목: `host-sync`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sail-sg/envpool](../../analyses/sail-sg__envpool.md)

- 근거: [envpool/core/action_buffer_queue.h · ActionBufferQueue::EnqueueBulk / Dequeue](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/action_buffer_queue.h), [envpool/core/state_buffer.h · StateBuffer::Allocate (offsets_.fetch_add(num_players<<32|1))](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer.h)
- 학습에 쓰는 법: 파이썬 GIL·프로세스 간 직렬화 없이 워커 스레드가 행동을 꺼내고 결과를 쓰도록 하는 CPU 환경 서버의 핵심 구조
- 함정: 큐 크기 num_envs*2 고정; 한 env 에 행동 두 번 넣으면 pending_ 검사로 막음
- 함정: 플레이어 오프셋과 공유 오프셋을 64비트 하나에 묶어 한 번의 fetch_add 로 갱신(상위 32비트=player)

```
uint64_t pos = alloc_ptr_.fetch_add(action.size());
for (i...) queue_[(pos + i) % queue_size_] = action[i];
sem_.signal(action.size());
uint64_t increment = static_cast<uint64_t>(num_players) << 32 | 1;
uint64_t offsets = offsets_.fetch_add(increment);
```

