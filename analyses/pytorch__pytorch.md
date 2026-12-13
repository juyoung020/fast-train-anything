# pytorch/pytorch — torch.compile (Dynamo + Inductor)

Based on commit `b78a024aa67e23c629197d2981bc4aa0121da583`. Not the whole repository: only the hot paths of `torch/_inductor` and `torch/_dynamo` were read.

## Overview
- Dynamo intercepts Python bytecode to build an FX graph (guards record the reuse conditions), AOTAutograd traces forward and backward together, and Inductor lowers to a loop IR and generates Triton (GPU), C++ vectorized (CPU) and template (GEMM/attention) kernels.
- The key points for training speedup are (1) automatic fusion of elementwise and reduction operations, (2) automatic tuning of kernel configurations, (3) removing launch overhead with CUDA Graphs, (4) recompilation control.

## Speed claims
No official numeric claims in the repository code (benchmarks are on a separate dashboard).

## Techniques

### 1. Saved-bytes score fusion (`fusion-by-saved-bytes`)
- Bottleneck: an HBM round trip + kernel launch for every elementwise operation.
- Implementation: `Scheduler.fuse_nodes_once` sorts candidates by `can_fuse` (legality) and `score_fusion_memory` (sum of the sizes of shared dependent buffers, with an overlap-ratio bonus if the same buffer is indexed differently) and combines greedily.
- Limits: `max_fusion_size=64`, `score_fusion_memory_threshold=10`, an upper bound on the number of unique input/output buffers after fusion (`fusion_prevent_too_many_reads_and_writes`).
- Use in training: wrap elementwise chains like observation normalization, reward computation and GAE with `torch.compile`. Even when writing by hand, decide the fusion order by "how many bytes do two stages share in the same buffer".

### 2. Deciding fusion by measurement (`benchmark-gated-fusion`)
`speedup_by_fusion`: when `benchmark_fusion` is on, fused and unfused kernels are compiled and measured asynchronously, and fused only if faster. Attaching a reduction to a template epilogue is rejected without measurement.

### 3. GEMM template epilogue fusion + L2 swizzle (`epilogue-fusion`, `l2-tile-rasterization-swizzle`)
`kernel/templates/triton_mm.py.jinja`:
```python
width = GROUP_M * grid_n
group_id = pid // width
group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
pid_m = group_id * GROUP_M + (pid % group_size)
pid_n = (pid % width) // (group_size)
...
# rematerialize rm and rn to save registers
```
- GROUP_M row blocks are bundled so consecutive programs share the same B column tile → L2 hits.
- After the accumulation loop ends, indices are recomputed to save registers during the loop.
- Vector loads with the `tl.max_contiguous(tl.multiple_of(...))` hint only when the stride is contiguous.

### 4. Reduction kernel structure (`persistent-reduction`, `split-reduction-two-stage`, `reduction-launch-heuristics`)
- Short reductions: a whole row in the registers of one block (persistent). `multi_kernel` generates both persistent and looped forms and picks by measurement.
- Long reductions with few outputs: two-stage split or cooperative (inter-block synchronization) reduction.
- Warp-count formula: `r // 128` for an INNER reduction (≥8 elements per thread), at most 16 warps (r≤8192) / 32 warps.
- Pitfall: split reductions change the bit result. For half/bf16 variance, two-step and Welford are chosen by size (training gradients are sensitive to the accumulation order).

### 5. Coordinate-descent autotuning (`coordinate-descent-autotune`)
From the best heuristic configuration, try neighboring values (radius) one axis at a time, adopting only improvements of 0.1% or more. Results are cached with a key of source hash + size hint.

### 6. Padding (`pad-strides-to-alignment`)
Padding of matmul dimensions (tensor cores), and padding of elementwise/reduction tensor strides to 128 bytes (maximum warp transaction). Off on CPU.

### 7. CUDA Graph tree (`cuda-graph-capture`)
Several graphs share one memory pool, recording and replaying either B or B' after graph A, and the memory required is max(A+B, A+B'). Live outputs are tracked and not overwritten. Pitfall: holding on to an output tensor until the next iteration overwrites it.

### 8. Recompilation control (`static-then-dynamic-recompile`)
Fully static at first; when the shape wobbles and a guard fails, only the wobbling dimensions are marked dynamic and recompiled. Beyond `recompile_limit=8`, it silently falls back to eager.

### 9. Communication-compute reordering (`comm-compute-reorder`)
`comms.py`: pull collective communication earlier (raise_comms) and push waits later (sink_waits) to overlap with independent computation, stopping the movement that would increase peak memory.

### 10. Buffer reuse (`liveness-buffer-reuse`)
Reuse of dead buffers via live ranges (LiveRange) + in-place operations.

### 11. CPU microkernel (`register-blocked-microkernel`)
`codegen/cpp_micro_gemm.py`: `VectorizedN<ROWS*COLS>` accumulators, A-element broadcast × B-vector FMA, B prefetch k+block_k ahead. AVX2 block candidates (4,24)/(4,16)/(8,8), AVX512 and VNNI (`_mm512_dpbusd_epi32`, k unrolled twice), AMX (16×32 BF16 tiles, caching the int8-dequantized B in an L1 buffer).

## Verification and measurement
- `test/inductor/` eager comparison, `compiler_bisector.py` (bisecting the wrong pass), `fuzzer.py` (configuration fuzzing).
- Autotuning results are cached on disk and remotely.

## Anti-patterns
- Exceeding the recompilation limit → a silent eager fallback. Check with `TORCH_LOGS=recompiles,graph_breaks`.
- If ties are judged as improvements, the tuner cycles.

## Sources
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/scheduler.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/runtime/triton_heuristics.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/runtime/coordinate_descent_tuner.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/kernel/templates/triton_mm.py.jinja
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/cudagraph_trees.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/comms.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/codegen/cpp_micro_gemm.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/codegen/memory_planning.py
- https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_dynamo/config.py
