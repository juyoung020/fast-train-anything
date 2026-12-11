# 워커가 최종 배치 배열의 자기 슬롯에 직접 기록(모으기 복사 없음) (`write-into-batch-slot`)

- 분류: `memory-layout`
- 병목: `memory-roundtrip`, `serialization`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sail-sg/envpool](../../analyses/sail-sg__envpool.md)

- 근거: [envpool/core/state_buffer.h · StateBuffer::Allocate -> WritableSlice{arr, done_write}](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer.h), [envpool/core/state_buffer_queue.h · StateBufferQueue::Wait (stock_buffer_ 스왑)](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer_queue.h)
- 학습에 쓰는 법: 관측 배치를 numpy 로 넘길 때 env별 배열을 stack 하지 말고 처음부터 [B, ...] 버퍼의 행에 쓰게 한다
- 함정: 다음 배치용 버퍼를 백그라운드 스레드(processor_count/64 개)가 미리 만들어 둠 — 할당 지연을 핫패스에서 제거

```
state.emplace_back(a[shared_offset]);   // 배치 배열의 한 행을 뷰로
return WritableSlice{.arr = std::move(state), .done_write = [this]() { Done(); }};
std::swap(queue_[offset], newbuf);      // 완성 버퍼는 넘기고 새 버퍼로 교체
```

