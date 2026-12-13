# microsoft/onnxruntime — graph optimization, MLAS, thread pool

Commit `f10bb94f27576067e79483470d63ffd8eaabc1df`.

## Techniques
1. **AArch64 asm SGEMM** (`register-blocked-microkernel`): `SgemmKernelNeon.S`: 4 `fmla v.4s, vB, vA.s[lane]` per row (16 columns).
2. **B panel packing** (`data-tiling-packed-layout`): `sgemm.cpp`: PanelB[STRIDEN×STRIDEK] 16-float aligned, constant weights are packed in advance.
3. **Calibrated spin then block** (`spin-then-sleep-worker-wait`): `SpinPause` calibrates the time of one iteration and converts µs → iteration count. Default ≈1M iterations. Steal interval = spin/100.
4. **Sharded loop counter** (`sharded-atomic-loop-counter`): `threadpool.cc`:
```cpp
struct alignas(64) LoopCounterShard { std::atomic<uint64_t> _next; uint64_t _end; };
uint64_t temp_start = _shards[my_shard]._next.fetch_add(block_size); // starting from the home shard
```
   Up to 8 shards, home shard = worker id % number of shards (locality for consecutive loops).
5. **Parallel section** (`parallel-section-task-amortization`): create the task once and reuse it for multiple loops.
6. **Work stealing** (`work-stealing-coprime-walk`): random traversal with a coprime stride.
7. **Pattern fusion** (`pattern-match-subgraph-fusion`): LayerNorm/GELU/Attention/MatMul+Add.
8. **Allocation planning and memory patterns** (`liveness-buffer-reuse`).

## Use in training
When using ORT inside a PyTorch training process, turn off spinning and reduce the number of intra-op threads. For CPU-environment parallelism, use sharded counters + parallel sections.

## Anti-patterns
Several thread pools spinning at the same time → core oversubscription.

## Sources
- https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/common/threadpool.cc
- https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/include/onnxruntime/core/platform/EigenNonBlockingThreadPool.h
- https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/mlas/lib/aarch64/SgemmKernelNeon.S
- https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/mlas/lib/sgemm.cpp
- https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/optimizer/layer_norm_fusion.cc
- https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/framework/allocation_planner.cc
