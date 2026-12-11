# 한 흐름을 여러 QP(경로)로 쪼개 흩뿌려 단일 경로 혼잡을 피함 (`multipath-packet-spraying`)

- 분류: `multi-device`
- 병목: `network-bandwidth`, `straggler`, `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [uccl-project/uccl](../../analyses/uccl-project__uccl.md)

- 근거: [collective/efa/transport_config.h · kMaxPath = kMaxDstQP * kMaxSrcQP](https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/collective/efa/transport_config.h), [collective/rdma/transport.cc · subflow next_ack_path_ / ucclsackh->path](https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/collective/rdma/transport.cc), [README.md · packet spraying with 256 paths](https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/README.md)
- 효과: claim: NCCL 대비 AllReduce 최대 2.5배; source: README.md; conditions: 6 HGX, 8x400G RoCE
- 학습에 쓰는 법: 다중 노드 학습의 큰 그래디언트 교환에서 ECMP 해시 충돌 꼬리 지연을 줄인다
- 함정: 적응 라우팅이 있으면 중복 ACK 가 손실이 아니라 재정렬 때문일 수 있어 DupAckThres 조정 필요(transport_config.h 주석)

