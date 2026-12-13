# Spray one flow across multiple QPs (paths) to avoid single-path congestion (`multipath-packet-spraying`)

- Category: `multi-device`
- Bottleneck: `network-bandwidth`, `straggler`, `tail-latency`
- Repositories: 1

Also known as: Split one flow across several QPs (paths) and scatter to avoid single-path congestion

## Cases

### [uccl-project/uccl](../../analyses/uccl-project__uccl.md)

- Evidence: [collective/efa/transport_config.h · kMaxPath = kMaxDstQP * kMaxSrcQP](https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/collective/efa/transport_config.h), [collective/rdma/transport.cc · subflow next_ack_path_ / ucclsackh->path](https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/collective/rdma/transport.cc), [README.md · packet spraying with 256 paths](https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/README.md)
- Effect: claim: AllReduce up to 2.5x versus NCCL; source: README.md; conditions: 6 HGX, 8x400G RoCE
- Use in training: Cut the ECMP hash-collision tail latency in large gradient exchanges of multi-node training
- Pitfalls: With adaptive routing, duplicate ACKs may be due to reordering rather than loss, so DupAckThres must be adjusted (transport_config.h comment)

