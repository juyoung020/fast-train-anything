# Split large transfers into slice_size pieces across multiple topology-preferred HCAs, bucket per device and batch-post per QP watermark (max_wr*num_qp) (`multi-nic-slice-striping`)

- Category: `multi-device`
- Bottleneck: `communication`, `launch-overhead`, `network-bandwidth`
- Repositories: 1

Also known as: Cut large transfers into slice_size pieces spread over several topology-preferred HCAs, bucket per device, and batch-post at each QP watermark (max_wr*num_qp)

## Cases

### [kvcache-ai/Mooncake](../../analyses/kvcache-ai__Mooncake.md)

- Evidence: [mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp · RdmaTransport::submitTransferTask (flush_pending_slices, kSubmitWatermark)](https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp), [mooncake-transfer-engine/src/topology.cpp · preferred_hca](https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/mooncake-transfer-engine/src/topology.cpp)
- Use in training: Spread cross-node weight distribution (trainer->rollout servers) and KV movement across multiple NICs to aggregate bandwidth
- Pitfalls: Pick NICs on the same PCIe switch/NUMA node as the GPU for fast P2P DMA (topology-preferred HCA)
- Pitfalls: Need a unit design that retries the whole range when one slice fails

```
const size_t kBlockSize = globalConfig().slice_size;
const size_t kSubmitWatermark = globalConfig().max_wr * globalConfig().num_qp_per_ep;
auto flush_pending_slices = [&]() {
    for (size_t dev = 0; dev < slices_by_device.size(); ++dev) {
        auto &bucket = slices_by_device[dev];
        if (bucket.empty()) continue;
        context_list_[dev]->submitPostSend(bucket);
```

