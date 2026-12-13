# deepseek-ai/3FS — Fire-Flyer File System

## Overview
An SSD+RDMA distributed filesystem. Handles random access to training data (no shuffle or prefetch layer needed), large-scale parallel checkpointing, and inference KV cache (replacing DRAM). Metadata is a stateless service on FoundationDB, and data uses CRAQ chain replication.

## Speed claims
| Claim | Condition |
|---|---|
| Reads about 6.6 TiB/s | 180 storage nodes (2x200G IB, 16 NVMe), 500+ clients |
| GraySort 110.5 TiB in 30 min 14 s = 3.66 TiB/min | 25 storage + 50 compute |
| KV cache read peak 40 GiB/s | Client 1x400G |
| (Fire-Flyer paper) checkpoint >10 GiB/s per node, every 5 minutes | A100 cluster |

## Techniques
1. **USRBIO (usrbio-shared-ring-zero-copy-io)**: FUSE does only open/stat. Data is submitted in batches through a shared-memory Iov (IB registration done by the daemon) and an io_uring-style ring Ior (io_depth). Design note: FUSE 4KiB reads stall at about 400K/s from kernel spinlock contention. One ring per thread is recommended.
2. **CRAQ read distribution (craq-read-any-replication)**: writes are serial head→tail, data pulled with RDMA Read, chunk locks, committed/pending two versions. Reads go to any replica in the chain. If pending, instead of querying the tail a special status is returned → retry/relaxed read.
3. **Traffic spreading during recovery (recovery-traffic-spread-chain-placement)**: the chain table is built as a BIBD (integer programming) so that reads from a failed SSD are shared 1/5 each by all other SSDs.
4. File chunks are placed in round-robin consecutive chains + random shuffle, and the client computes chunk IDs and chains itself, taking the metadata service off the path.
5. (DeepInfer QA) The KV cache uses 10+2 erasure coding; requests go to 11 nodes simultaneously and any 10 are used to reconstruct, hedging tail latency.

## Use in training
A loader that reads many small random samples: batched ring submission. Checkpoint frequently, on a minutes scale.

## Verification
P-language specification in specs/, fio USRBIO engine benchmark.

## Anti-patterns
Small random reads through the FUSE read path (lock contention).

## Sources
- https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/docs/design_notes.md
- https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/src/lib/api/UsrbIo.md
- https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/README.md
