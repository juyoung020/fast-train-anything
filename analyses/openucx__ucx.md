# openucx/ucx analysis

Commit b8816ba31116e947681a2259fb3398b00e59d4a9 · relevance partial

## Overview
An HPC and AI communication framework. UCS (common utilities, per-architecture copy, registration cache) / UCT (transports: IB, shared memory, CUDA IPC, etc.) / UCP (protocol selection: eager, rendezvous). The layer underneath NCCL plugins, MPI, Dask, Ray and more.

## Techniques
### Size-based copy dispatch (size-threshold-memcpy-dispatch)
`cpu.c::ucs_x86_nt_buffer_transfer`: memcpy under 3072B → if the total length exceeds nt_dest_threshold, non-temporal stores (AVX2/AVX512, `_mm_stream_*`) → otherwise ERMS `rep movsb` → vector copy. **No NT prefetch of the source**: if the line is Modified, it is written back, doubling the write pressure.

### Overlapping tail copy (overlapping-tail-copy)
```c
y0 = _mm256_loadu_si256(src);
y1 = _mm256_loadu_si256(src + len - 32);
_mm256_store_si256(dst, y0);
_mm256_storeu_si256(dst + len - 32, y1);
```
A 33~63B tail is handled with two 32B operations.

### Registration cache (registration-cache-lru)
`rcache.inl`: manages registered regions with an LRU, with a selectable lock mode.

### Protocol selection and rendezvous (alpha-beta-cost-model-select, rendezvous-zero-copy)
`proto_select.c`/`proto_perf.c` compare the performance functions of candidate protocols per size range. rndv: GET (receiver pulls), PUT, AM fallback, ppln (overlapped GPU staging), rkey_ptr (direct pointer, cheapest).

## Use in training
For observation passing in CPU-side multiprocess environments (vectorized env): direct shared-memory pointers for large buffers, NT stores for large copies, and pinned memory registered once and reused.

## Sources
- https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/arch/x86_64/cpu.c
- https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/arch/x86_64/cpu_nt_avx2.inl
- https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/memory/rcache.inl
- https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucp/rndv/AGENTS.md
