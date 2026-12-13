# kvcache-ai/Mooncake — disaggregated serving communication and storage

## Overview
Transfer Engine (RDMA, EFA, etc. data plane) + Store (a KV object pool in cluster memory). Used as the PD-disaggregation connector for vLLM and SGLang. Relevance on the training side is about RL weight distribution and splitting rollouts/scoring (partial).

## Techniques
1. **Multi-NIC slice distribution**: `rdma_transport.cpp` submitTransferTask: cut by slice_size and assign to the topology's preferred HCA (`topology.cpp` preferred_hca), with per-device buckets submitPostSend at each watermark (max_wr, num_qp_per_ep).
2. **Slice object pool**: `rdma_slice_pool.h`: a 2^k circular array + a thread-local cache fallback.
3. **Control/data plane separation**: the master handles only locations, and bytes go directly between clients (`docs/source/design/architecture.md`).
4. The data plane of PD/EPD disaggregation.

## Sources
- https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/docs/source/design/architecture.md
- https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp
- https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/mooncake-transfer-engine/src/topology.cpp
- https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/mooncake-transfer-engine/include/transport/rdma_transport/rdma_slice_pool.h
