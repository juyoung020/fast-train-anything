# GEMM producer warps spin on per-chunk system flags with ld.acquire.sys before TMA loads (`tile-flag-spin-wait-in-gemm`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `host-sync`
- Repositories: 1

Also known as: GEMM producer warp spin-waits on per-chunk system flags with ld.acquire.sys, then TMA-loads

## Cases

### [bytedance/flux](../../analyses/bytedance__flux.md)

- Evidence: [include/flux/cuda/system_barrier.hpp · GenericSystemBarrier::wait_eq / red_release](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/system_barrier.hpp), [src/ag_gemm/sm90_all_gather_gemm_tma_warpspecialized_cooperative.hpp · SystemBarrier::wait_eq(params.ptr_barrier, thread_idx, data_chunk_id_end, 1)](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/ag_gemm/sm90_all_gather_gemm_tma_warpspecialized_cooperative.hpp)
- Use in training: Wait for communication per chunk inside the consuming kernel instead of on host events, eliminating GPU idle at comm/compute boundaries.
- Pitfalls: Only thread 0 spins and the rest wait on sync, reducing memory traffic
- Pitfalls: Copies use cudaMemcpy (copy engine) on another stream and set the flag when done — no SMs spent on copying (design.md)
- Pitfalls: Flags must be reset before the next iteration (local_copy_and_reset kernel)

```
asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(state) : "l"(ptr));
// release: fence.acq_rel.sys; red.relaxed.sys.global.add.s32
if (thread_idx == 0) { while (ld_acquire(flag_ptr) != val) {} }
Sync::sync();
```

