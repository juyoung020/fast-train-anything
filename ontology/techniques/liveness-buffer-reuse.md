# Sort tensor live intervals by size descending, assign each the lowest non-overlapping offset (greedy-by-size) (`liveness-buffer-reuse`)

- Category: `memory-saving`
- Bottleneck: `cache-miss`, `gpu-idle`, `host-sync`, `launch-overhead`, `memory-bandwidth`, `memory-capacity`
- Repositories: 8

Also known as: Analyze buffer lifetimes to reuse dead intermediate buffers for new same-size buffers, with in-place ops when possible / Graph-level static memory planning - tensors with non-overlapping lifetimes share storage / Insert del statements into the trace right after last use to free tensors immediately (lower peak memory) / Internal-buffer lifetimes -> sub-allocate in one arena per device with a TLSF allocator, separating copy buffers and compute buffers into different lanes (arenas) to prevent false dependencies / Reuse buffer indices from tensor lifetimes in the topologically sorted execution order (minimum buffer count) / Reuse dead work-array slots from a LIFO stack via per-node reference counts in the expression graph / Sort tensor live-range records by size descending and assign the lowest non-overlapping offset (greedy-by-size, Pisarchyk 2020); views share the source offset / The allocation planner builds buffer-reuse indices from tensor lifetimes, and records the memory pattern of repeated runs to allocate one large block at once

## Cases

### [Lightning-AI/lightning-thunder](../../analyses/Lightning-AI__lightning-thunder.md)

- Evidence: [thunder/executors/passes.py · del_last_used / _del_last_used](https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/executors/passes.py)
- Use in training: In Python training loops, drop references to large intermediate tensors right after last use

### [apache/tvm](../../analyses/apache__tvm.md)

- Evidence: [src/relax/transform/static_plan_block_memory.cc · StaticPlanBlockMemory](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/relax/transform/static_plan_block_memory.cc)
- Use in training: Combined with CUDA Graphs, addresses stay fixed so no recapture is needed
- Pitfalls: Dynamic shapes need upper-bound annotations for static planning

### [casadi/casadi](../../analyses/casadi__casadi.md)

- Evidence: [casadi/core/sx_function.cpp · SXFunction::init (refcount, std::stack<int> unused, live_variables_, worksize_)](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sx_function.cpp)
- Use in training: Estimate - in generated kernels, reduce intermediate count to simultaneously live values rather than node count so they fit in registers/cache.

```
casadi_int remaining = --refcount.at(ch_ind);
if (remaining==0) unused.push(place[ch_ind]);
...
if (live_variables_ && !unused.empty()) {
  res[c] = place[res[c]] = unused.top();
```

### [facebookincubator/AITemplate](../../analyses/facebookincubator__AITemplate.md)

- Evidence: [python/aitemplate/compiler/transform/memory_planning.py · _greedy_by_size_memory_planning](https://github.com/facebookincubator/AITemplate/blob/42a765e0b530230bd9e2cd37c03200ac4aace2e8/python/aitemplate/compiler/transform/memory_planning.py)
- Use in training: Assign offsets for static-graph activations within one blob
- Pitfalls: Assumes static shapes — dynamic shapes are sized at maximum

```
# sort tensor usage records in non-increasing order by their sizes
sorted_tensor_usage_records = sorted(
    tensor_usage_records, key=lambda r: r.size, reverse=True
)
```

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- Evidence: [onnxruntime/core/framework/allocation_planner.cc · PlannerImpl](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/framework/allocation_planner.cc), [onnxruntime/core/framework/allocation_planner_reuse_index.h · reuse index](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/framework/allocation_planner_reuse_index.h)
- Use in training: Fixed-shape inference removes per-call allocation with the memory pattern
- Pitfalls: If input shapes change, the memory pattern is recomputed

### [onera/acetone](../../analyses/onera__acetone.md)

- Evidence: [src/acetone_nnet/graph/graph_interpretor.py · assign_liveliness_index / tri_topo (max_path)](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/graph/graph_interpretor.py)
- Use in training: Reusing the intermediate buffers of a fixed graph (observation preprocessing, policy network) by lifetime minimizes static memory use
- Pitfalls: Per the code-comment TODO, the case that needs allocation before freeing the preceding output is not yet handled

```
for p in n.previous_layer:
    if all(s.idx in indexes for s in p.next_layer if s.idx != n.idx):
        available_indexes.appendleft(indexes[p.idx])
if len(available_indexes) == 0:
    available_indexes.append(index_count); index_count += 1
indexes[n.idx] = available_indexes.popleft()
```

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- Evidence: [torch/_inductor/codegen/memory_planning.py · LiveRange / MemoryPlanner](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/codegen/memory_planning.py), [torch/_inductor/config.py · allow_buffer_reuse / inplace_buffers / memory_planning](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py)
- Use in training: Putting rollout buffers and intermediate activations in a pre-planned pool removes allocator calls and fragmentation
- Pitfalls: Global pool planning (memory_planning) is off by default - size expressions get complicated with dynamic shapes

```
class LiveRange:
    A range where a given tensor is live.  Begin and end are both counters
    representing points in the program of grouped memory operations.
```

### [tinygrad/tinygrad](../../analyses/tinygrad__tinygrad.md)

- Evidence: [tinygrad/codegen/memory.py · memory_plan_rewrite](https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/memory.py)
- Use in training: Reusing asynchronous H2D copy buffers in the same pool as compute buffers serializes copy and compute - separate the pools
- Pitfalls: Copy buffers extend their lifetime (buf_hold) to prevent reuse before the asynchronous copy ends

```
# separate copy and compute buffers into different lanes to avoid introducing dependencies (copy->compute->copy)
def _key(b:UOp): return (b.device, 1 if b in copy_bufs else 0)
peaks = defaultdict(lambda: (0, TLSFAllocator(total_memory, block_size=block_size, lv2_cnt=32)))
print(f"memory reduced from {omem:.2f} MB -> {nmem:.2f} MB ...")
```

