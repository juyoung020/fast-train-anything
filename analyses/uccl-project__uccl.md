# uccl-project/uccl analysis

Commit 0f9e06ff3efaaee95a11bf59cd247ccc6288a783 · relevance partial

## Overview
A communication library that rewrites the network transport layer in software while keeping the NCCL API. Collectives (NCCL plugin), P2P (KV cache and RL weight transfer), and EP (DeepEP on EFA, Broadcom NICs and AMD).

## Speed claims
| Claim | Condition |
|---|---|
| AllReduce up to 2.5x vs NCCL | 6 HGX (H100x8), 8x400G RoCE |
| AllReduce up to 3.7x vs NCCL | 2x g4dn.8xlarge (T4), 50G ENA |

## Techniques
- **Packet spraying (multipath-packet-spraying)**: uses src QP x dst QP as paths, up to 256 paths (`kMaxPath`). Existing transports send large data over 1 or a few paths and are vulnerable to congestion.
- **Congestion-control choices**: Timely, Swift, EQDS (receiver-driven), selective retransmission.
- **Small-message bypass (small-message-bypass-path)**: under 9000 B bypasses the timing wheel, under 8192 B reuses a cached QP.
- **Fixed constants (compile-time-dims)**: static_assert that the number of paths and history size are powers of 2.

## Use in training
In cloud multi-node training, swap in the NCCL plugin. For local RL, take only the principle (separating paths by a size threshold).

## Sources
- https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/README.md
- https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/collective/rdma/transport_config.h
- https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/collective/efa/transport_config.h
