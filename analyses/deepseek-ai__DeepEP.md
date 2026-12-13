# deepseek-ai/DeepEP analysis

Commit 091d508330867de3e77c00c2c1afda14bb6e1219 (V2.6)

## Overview
MoE expert-parallel all-to-all (dispatch: tokens to the expert GPUs, combine: results gathered back to the original GPU with a weighted sum). V2 dropped the NVSHMEM backend and moved to **NCCL Gin** (a device-side communication API), and kernels are compiled at run time with **DeepJIT**. Requirements: Hopper or later, NVLink (intra-node), RDMA (inter-node).

## Speed claims
The current README has no fixed numeric table (the V1 table was removed with its documentation in V2.5).

## Techniques
### 1. GPU-initiated RDMA (gpu-initiated-rdma)
`impls/ep/dispatch.cuh`: one warp is treated as a channel and assigned a QP with `get_qp_mode`; using the `comm::NCCLGin` object, `put` (data) and `put_value` (counters) are issued directly from the kernel. With no host proxy thread or kernel boundary, latency is small.

### 2. TMA bulk copy + cache hint (tma-cache-hint-evict-first)
`common/ptx.cuh`:
```cpp
// load: data to be discarded soon → L2 evict_first
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint
// store: data to be used soon → evict_normal
cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint
// combine subtraction uses TMA reduce-store
cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32
```
One token (hidden bytes) is loaded into shared memory with a single instruction, and completion is awaited with an mbarrier.

### 3. L1 no-allocate non-coherent load (l1-no-allocate-streaming-load)
`ld.L1::no_allocate.L2::cache_hint.global.nc.v4.s32`: so that data read only once does not pollute L1. Signals use `ld.acquire.sys` / `st.release.sys` / `red.release.sys.global.add` to guarantee memory ordering at minimal cost.

### 4. Warp role specialization (warp-role-specialization)
The notify warp counts the number of destination ranks per token, does a prefix sum with `warp_inclusive_sum`, then writes the counters remotely. The dispatch warps load and send tokens with TMA at the same time.

### 5. Analytic SM and QP counts (analytic-sm-qp-count)
Instead of autotuning, the number of SMs and QPs is computed from topology and communication volume (`get_theoretical_num_sms`). Since communication consumes SMs, this is to guarantee the compute kernels their share.

### 6. Deferred epilogue overlap (deferred-epilogue-overlap) / FP8 dispatch (low-precision-communication)
`defer_epilogue=True` + `async_with_compute_stream=True` → returns `EventOverlap`, and the epilogue runs in `.wait()`. dispatch supports FP8 + scale tuple input.

### 7. JIT + spill rejection (nvrtc-runtime-cache)
With `EP_JIT_CHECK_NO_SPILLS` and `EP_JIT_CHECK_NO_LOCAL_MEMORY`, a kernel with spills can itself be rejected: a good example of making register-level quality a build condition.

## Verification
Per-feature scripts such as tests/ep and tests/bucket.

## Anti-patterns
Copies between PyTorch tensors and communication buffers (wasting SMs): removed in V2.

## Use in training
It cannot be used directly on a consumer-GPU single node, but four principles apply to simulation kernels as is: (1) communication whose size is data-dependent is done device-side, (2) large contiguous movement uses TMA, (3) one-time loads are L1 no-allocate, (4) zero spills as a build gate.

## Sources
- https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md
- https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/common/ptx.cuh
- https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/impls/ep/dispatch.cuh
- https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/csrc/buffers/ep.hpp
