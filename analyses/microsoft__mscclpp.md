# microsoft/mscclpp analysis

Commit 800fd558a18ad3229493366be5edf5509806f098

## Overview
A "GPU-driven communication stack". Channels are passed to the kernel as device handles and a single thread calls `put/get/signal/flush/wait`. MemoryChannel (direct NVLink), PortChannel (IB via a proxy), SwitchChannel (NVLS). The aim is to write application-specific collectives by hand and fuse them with compute.

## Speed claims
Only the NCCL comparison figure in the README (no numbers in text).

## Techniques
- **Device-side channel (device-side-channel-primitives)**: put right at the end of the compute kernel → removes kernel boundaries and host synchronization.
- **LL16/LL8 packets (flag-in-data-protocol)**: `packet_device.hpp`, same principle as NCCL LL.
- **Epoch flag + double scratch (epoch-flag-double-buffer)**: in `allreduce_allpair_packet.cu` per-block flags are kept in device memory and incremented on every call, and scratch alternates with `flag % numScratchBuff` → no buffer cleanup needed, safe even for graph replay.
- **Per-size variant kernels (algo-variant-per-size)**: allpair_packet, fullmesh, nvls_packet, nvls_block/warp_pipeline, rsag, rsag_pipeline, zero_copy.

## Verification
Language-package-level tests, H100/MI300X CI, NCCL/RCCL test runs.

## Use in training
Remove memset on repeatedly exchanged buffers with a generation number. Put multi-GPU simulation halos from inside the compute kernel.

## Sources
- https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/README.md
- https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/include/mscclpp/packet_device.hpp
- https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/src/ext/collectives/allreduce/allreduce_allpair_packet.cu
