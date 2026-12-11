# 큰 전송을 slice_size 조각으로 잘라 토폴로지 선호 HCA 여러 개에 분산, 장치별 버킷에 모아 QP 워터마크(max_wr*num_qp)마다 일괄 post (`multi-nic-slice-striping`)

- 분류: `multi-device`
- 병목: `communication`, `launch-overhead`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [kvcache-ai/Mooncake](../../analyses/kvcache-ai__Mooncake.md)

- 근거: [mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp · RdmaTransport::submitTransferTask (flush_pending_slices, kSubmitWatermark)](https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp), [mooncake-transfer-engine/src/topology.cpp · preferred_hca](https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/mooncake-transfer-engine/src/topology.cpp)
- 학습에 쓰는 법: 노드 간 가중치 배포(학습기→롤아웃 서버)·KV 이동을 NIC 여러 장에 나눠 대역폭을 합친다
- 함정: GPU 와 같은 PCIe 스위치·NUMA 에 붙은 NIC 을 골라야 P2P DMA 가 빠르다(topology-preferred HCA)
- 함정: slice 하나 실패 시 전체 범위를 재시도하는 단위 설계 필요

```
const size_t kBlockSize = globalConfig().slice_size;
const size_t kSubmitWatermark = globalConfig().max_wr * globalConfig().num_qp_per_ep;
auto flush_pending_slices = [&]() {
    for (size_t dev = 0; dev < slices_by_device.size(); ++dev) {
        auto &bucket = slices_by_device[dev];
        if (bucket.empty()) continue;
        context_list_[dev]->submitPostSend(bucket);
```

