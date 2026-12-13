# apache/tvm — Relax + TensorIR + MetaSchedule/dlight

Commit `77f5bb6f91353a417178941c3e2569cf8d26f722`.

## Overview
Graph level (Relax): operator fusion (`fuse_ops.cc`), static memory planning, CUDA Graph rewriting. Loop level (TensorIR): schedule primitives (split/reorder/bind/cache_read/compute_at/vectorize/storage_align/rfactor) are applied with dlight rules (immediate) or MetaSchedule (autotuning).

## Speed claims
No official numbers in the code.

## Techniques

### 1. Multi-level tiling sketch (`multi-level-tiling-sketch`)
`multi_level_tiling.cc`: spatial axes S and reduction axes R are split according to the structure string and mapped to block, vthread, thread and register. For the loops at the designated stage: `CacheRead(scope="shared")` + `ComputeAt` + iterator fuse + cooperative-load annotation. Writes go through a `local` (register) cache and then write back. `max_innermost_factor` prevents register blow-up.

### 2. dlight Matmul rule: register tiles, vectorization, padding (`register-blocked-microkernel`, `smem-row-padding`)
```python
by, vy, ty, yi = sch.split(y, [None, vthread_y, block_size_y, micro_size_y])
bx, vx, tx, xi = sch.split(x, [None, vthread_x, block_size_x, micro_size_x])
ko, ki = sch.split(k, factors=[None, micro_size_k])
l2g = sch.cache_write(main_block, 0, "local")   # per-thread micro tile in registers
sch.storage_align(block, 0, axis=1, factor=8, offset=vec_len)  # shared-memory row padding
```
Default configuration micro 4×4, micro_k 8~16, unroll 256, vector 1~2. Boundary branches are removed with `pad_einsum`.

### 3. GEMV rule (`warp-shuffle-reduction`, `rule-based-schedule-fallback`)
Partial sums with `rfactor` twice (vector × thread → thread), and a shared-memory allreduce when a warp shuffle is not possible. LOAD_V_VEC=8, UNROLL=256, TS/TR=16/32.

### 4. Evolutionary search + learned cost model (`learned-cost-model-evolutionary-tuning`)
Sample the initial population → mutation evolution → measure only the XGBoost-predicted top + ε-greedy random ones → retrain. The model is not used before 100 measurements. Results are in a JSON DB (`persistent-disk-result-cache`).

### 5. Software pipeline injection (`multistage-async-copy-pipeline`)
The annotated loop is rewritten into producer/consumer stages, buffers are replicated by the number of stages, and the version is selected with `floormod`.

### 6. CUDA Graph rewriting and static memory planning (`cuda-graph-capture`, `liveness-buffer-reuse`)
Regions with only constant-shape internal allocations + kernel launches become a capture function. Addresses are fixed by static memory planning.

## Verification
IR transformation unit tests (`tests/python/relax/...`).

## Anti-patterns
- The cost model is useless early in tuning (<100 measurements): a measurement budget set too small is equivalent to random search.

## Sources
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/meta_schedule/schedule_rule/multi_level_tiling.cc
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/dlight/gpu/matmul.py
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/dlight/gpu/gemv.py
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/meta_schedule/search_strategy/evolutionary_search.cc
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/meta_schedule/cost_model/xgb_model.py
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/transform/inject_software_pipeline.cc
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/relax/transform/rewrite_cuda_graph.cc
- https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/relax/transform/static_plan_block_memory.cc
