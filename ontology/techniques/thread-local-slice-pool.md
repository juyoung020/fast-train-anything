# 전송 조각 객체를 2의 거듭제곱 원형 배열 풀(head/tail 마스크)과 스레드 로컬 캐시에서 재사용 — 할당자 락·new/delete 제거 (`thread-local-slice-pool`)

- 분류: `thread-sync-reduction`
- 병목: `launch-overhead`, `lock-contention`
- 사용 저장소: 1개

## 사례

### [kvcache-ai/Mooncake](../../analyses/kvcache-ai__Mooncake.md)

- 근거: [mooncake-transfer-engine/include/transport/rdma_transport/rdma_slice_pool.h · RdmaSlicePool::allocate](https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/mooncake-transfer-engine/include/transport/rdma_transport/rdma_slice_pool.h)
- 학습에 쓰는 법: 스텝마다 작은 객체(전송 요청·관측 묶음)를 만드는 호스트 코드는 스레드 로컬 풀로 할당 락을 없앤다
- 함정: 최대 용량(65536) 넘으면 일반 할당으로 폴백

```
static constexpr size_t kInitialCapacity = 4096;
Transport::Slice* allocate(Transport::ThreadLocalSliceCache* fallback = nullptr) {
    if (head_ != tail_) {
        const size_t mask = lazy_delete_slices_.size() - 1;
        Transport::Slice* slice = lazy_delete_slices_[tail_ & mask];
        ++tail_;
```

