# kvcache-ai/Mooncake — 분리형 서빙 통신·저장

## 개요
Transfer Engine(RDMA·EFA 등 데이터 평면) + Store(클러스터 메모리 KV 객체 풀). vLLM·SGLang 의 PD 분리 커넥터로 쓰인다. 학습 쪽 관련성은 RL 가중치 배포·롤아웃/채점 분리 정도(partial).

## 기법
1. **멀티 NIC 조각 분산** — `rdma_transport.cpp` submitTransferTask: slice_size 로 자르고 토폴로지 선호 HCA(`topology.cpp` preferred_hca)에 배정, 장치별 버킷을 워터마크(max_wr·num_qp_per_ep)마다 submitPostSend.
2. **조각 객체 풀** — `rdma_slice_pool.h`: 2^k 원형 배열 + 스레드 로컬 캐시 폴백.
3. **제어/데이터 평면 분리** — 마스터는 위치만, 바이트는 클라이언트 간 직접(`docs/source/design/architecture.md`).
4. PD/EPD 분리의 데이터 평면.

## 출처
- https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/docs/source/design/architecture.md
- https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp
- https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/mooncake-transfer-engine/src/topology.cpp
- https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/mooncake-transfer-engine/include/transport/rdma_transport/rdma_slice_pool.h
