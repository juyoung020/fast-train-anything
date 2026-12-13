# NVIDIA/nvshmem analysis

Commit 213046a97553aec744ec41caa7b1eb77dfba806b

## Overview
OpenSHMEM-based GPU partitioned global address space (PGAS). Buffers allocated on the symmetric heap are accessed with put/get/atomic/signal/collective from the host, streams and **inside kernels**. IBGDA transport has the GPU drive the NIC directly.

## Speed claims
No numbers in the README.

## Techniques
### GPU-initiated RDMA (gpu-initiated-rdma)
`ibgda_device.cuh::ibgda_post_send`: after writing the WQE, prod_idx is advanced with `atomicMax`, and only if it actually grew: barrier → doorbell record update → barrier → release store to the BlueFlame register.

### Atomic slot reservation (atomic-ring-slot-reservation)
`ibgda_reserve_wqe_slots`: a contiguous range is reserved with one `atomicAdd(resv_head, num_wqes)`, and by the monotonicity "if the last slot is free, the earlier slots are free too" it waits only once. If it is not shared across CTAs, `atomicAdd_block`.

### Warp coalescing (warp-coalesced-requests)
`__match_all_sync` checks that the whole warp targets the same PE → only lane 0 looks up the QP → distributed with `__shfl_sync`. WQEs are also inline-coalesced per warp (`ibgda_write_rdma_write_inl_wqe_combine_warp`).

### Symmetric heap (symmetric-heap-pgas)
The same offset on all PEs → remote address = base + offset.

## Verification and measurement
Latency and bandwidth programs in perftest/device and perftest/host.

## Use in training
The principles apply to appending to a GPU experience buffer (atomic reservation), warp-aggregated atomics, and multi-GPU halo put.

## Sources
- https://github.com/NVIDIA/nvshmem/blob/213046a97553aec744ec41caa7b1eb77dfba806b/src/include/non_abi/device/pt-to-pt/ibgda_device.cuh
- https://github.com/NVIDIA/nvshmem/blob/213046a97553aec744ec41caa7b1eb77dfba806b/README.md
