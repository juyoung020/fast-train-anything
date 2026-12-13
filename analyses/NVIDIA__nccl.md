# NVIDIA/nccl analysis

Commit 351f33fd087e0c4d0cfb99f1c61dc13da7996c28 · 2026-12-12

## Overview
The de facto standard for multi-GPU collective communication (all-reduce, all-gather, reduce-scatter, broadcast, send/recv). Three layers:
1. **Topology and search** (src/graph): builds a graph of PCIe, NVLink, NVSwitch and NICs, and decides ring and tree paths and channel counts.
2. **Cost model** (src/tuning): builds a `latency + bytes/effective bandwidth` table for each algorithm (Ring/Tree/NVLS/CollNet/PAT) x protocol (Simple/LL/LL128) and picks the minimum per message size.
3. **Device kernels** (src/device): a channel = one CTA, and the per-protocol Primitives template does receive, reduce and send in one loop per FIFO slot.

## Speed claims
No fixed numbers in the repository README or documentation (performance numbers are measured with nccl-tests).

## Techniques

### 1. Flag-in-data protocols LL / LL128 (flag-in-data-protocol)
- Bottleneck: for small messages, the memory fence needed to signal "data written" plus a separate flag-write round trip.
- Implementation: `prims_ll.h` puts 4B data, 4B flag, 4B data and 4B flag together in one 16B store (`st.volatile.global.v4.u32`). The receiver reads 16B at once and polls until both flags have the expected value. A 16B store appears atomic, so no fence is needed.
- LL128 (`prims_ll128.h`): a warp writes a 128B line and only the last 8B of each line (flagThread) is a flag → efficiency 120/128. The whole warp decides whether to reload with `__any_sync`.
```cpp
load128(ptr + u * WARP_SIZE, vr[u], vr[u + 1]);
needReload |= flagThread && (vr[u + 1] != flag);
} while (__any_sync(WARP_MASK, needReload));
```
- Effect (model in code): LL bandwidth = busBw*0.5, LL128 = busBw*0.92 (src/tuning/ring.cc).
- Pitfalls: LL128 is enabled only on paths where 128B atomicity is guaranteed. Flag values cycle, so there is a cleanup at the end that overwrites the whole slice with flags.

### 2. Algorithm and protocol selection by cost model (alpha-beta-cost-model-select)
`ring.cc`: `busBw = bw * nChannels`, `generalBandwidths = busBw * nRanks / nSteps` after applying the protocol coefficient, latency is `(nSteps - nInterSteps)*intraLat + nInterSteps*interLat`. Tree all-reduce latency is `2((nRanks/nNodes-1) intraLat + log2(nNodes) interLat)`. Tree and LL win for small messages; ring and Simple win for large ones.
- Use in training: for hand-written communication too (for example a multi-GPU simulation halo), measure alpha (latency) and beta (bandwidth) and choose the path per size.

### 3. Sliced FIFO pipeline (sliced-step-fifo-pipeline)
The buffer is divided into `NCCL_STEPS` slots, and the sender **caches** the remote head (`sendConnHeadCache`) and rereads it only when the slots run out. Data is published by `__threadfence_system()` (sm90+) and then the tail is incremented. The Simple protocol takes `SlicePerChunk x StepPerSlice` as a template constant and unrolls the loop.

### 4. 128-bit pack reduce and copy (vectorized-reduce-copy-unroll)
`common_kernel.h::reduceCopyPacks`: hunk = Unroll x 32 x BytePerPack. Load Unroll elements of source 0 → load and reduce sources 1..MinSrcs → store to destinations. MinSrcs/MaxSrcs/MultimemSrcs are all template arguments, so branches disappear at compile time. Credits are polled as volatile, so data is also loaded as volatile (ordering guarantee).

### 5. Deferred register rearrangement (deferred-register-shuffle)
The flagThread of LL128 loads only half of the data, so registers must be moved, and this shuffle causes a dependency stall; so it is split into `loadRegsBegin` (issue the load) and `loadRegsFinish` (rearrangement), with polling of remote peer data inserted in between.

### 6. Topology search and NVLS
`src/graph/search.cc` finds the paths, and if an NVSwitch is present, `multimem.ld_reduce` reduces in the switch (NVLS). Not applicable on consumer GPUs.

## Verification and measurement
- Correctness and performance are in the nccl-tests repository (busbw metric). The documentation says to measure hardware limits first with nvbandwidth/nvloom/ib_write_bw.

## Anti-patterns
- Pinning in production an NCCL_ALGO/PROTO chosen from a single benchmark: the documentation advises against it.

## Sources
- https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_ll.h
- https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_ll128.h
- https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_simple.h
- https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/common_kernel.h
- https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/ring.cc
- https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/contrib/architecture/learning/en/math-and-performance.md
- https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/userguide/source/troubleshooting/performance_and_tuning.rst
