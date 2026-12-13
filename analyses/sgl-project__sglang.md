# sgl-project/sglang — a RadixAttention serving engine

## Overview
A serving engine in the same class as vLLM. Its differentiators are (1) a radix-tree prefix cache and prefix-first scheduling, (2) an overlap loop that overlaps CPU scheduling with GPU computation, (3) HiCache hierarchical KV, (4) its own kernel suite built with JIT (`python/sglang/kernels`). Widely used as the rollout engine of RL training frameworks (verl, slime, etc.).

## Speed claims
No fixed numeric claims in the code.

## Techniques
1. **RadixAttention**: `radix_cache.py`: RadixKey.match returns the common prefix length rounded down to page units and TreeNode.lock_ref protects nodes in use. The eviction policy is swapped through the LRU/LFU/FIFO/MRU strategy classes of `evict_policy.py`.
2. **Prefix-first scheduling**: `schedule_policies/policy.py` LPM, DFS_WEIGHT.
3. **Overlap loop**: `scheduler.py` event_loop_overlap: postpones processing the previous batch's results (pop_and_process) until after launching the next batch. The next input tokens are gathered on the GPU with `future_map.output_tokens_buf[batch.req_pool_indices]` → removes the GPU→CPU→GPU round trip of the sampled tokens. The copy stream is a separate priority stream.
4. **HiCache** — `kvcacheio/hicache.cuh`:
```cpp
asm volatile("ld.global.L1::no_allocate.v2.b32 {%0,%1},[%2];" ...);
```
   Keeps the write-back traffic of KV writes that pass through only once from polluting L1. A transfer group takes the vector path only when 128B aligned.
5. **L2 bulk prefetch**: `speculative/l2_prefetch.cuh`: takes an (address, bytes) table and each thread does `cp.async.bulk.prefetch.L2.global`.
6. **MoE alignment**: `moe/moe_align_kernel.cu` moe_align_single_cta_kernel: one thread = one assignment, holding the rank in a register through a shared-memory histogram atomicAdd, then a warp inclusive_sum → warp 0 scans the warp sums → computes block-size-padded offsets.
7. A decode CUDA Graph runner (`decode_cuda_graph_runner.py`), and many graph runners for speculative decoding.

## Use in training
- RL rollouts: n samples of the same prompt → prefix sharing + LPM. The overlap-loop pattern applies as is to the environment step loop too (the next action goes straight from a GPU buffer into the input).

## Verification
- Unit tests such as test/registered/unit/managers/test_schedule_policy.py.

## Anti-patterns
- Splitting a non-temporal load into 32-bit pieces loses the hint (comment).

## Sources
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/mem_cache/radix_cache.py
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/mem_cache/evict_policy.py
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/managers/scheduler.py
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/managers/overlap_utils.py
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/managers/schedule_policies/policy.py
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/speculative/l2_prefetch.cuh
- https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/moe/moe_align_kernel.cu
