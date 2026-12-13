# LMCache/LMCache — KV cache tiers

## Overview
Attached next to a serving engine, it stores and reuses KV in tiers. The goal is lower TTFT (README).

## Techniques
1. **Tiered offload**: `lmcache/v1/memory_management.py`: the pinned-memory allocation function is chosen from combinations of shm, hugepage and NUMA. GDS (cuFile) backend.
2. **Fused chunk transfer**: `csrc/cuda/mem_kernels.cu` FusedTransferPack: chunk pointer/length bundles are passed as by-value kernel arguments (4KB), with blockIdx.z selecting the chunk.
3. **Double-slot overlap**: `blend_kernels.cu` execute_cb_retrieve_plan: staging on a pool stream, compute on the caller's stream, even/odd events copy_done[2]/compute_done[2].
4. **CacheGen compression**: `ac_enc.cu` encode_kernel: one thread per (layer, channel) does arithmetic coding.
5. **CacheBlend**: non-prefix reuse + selective recomputation.

## Sources
- https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/lmcache/v1/memory_management.py
- https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/csrc/cuda/mem_kernels.cu
- https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/csrc/cuda/blend_kernels.cu
- https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/csrc/cuda/ac_enc.cu
- https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/README.md
