# Gather active threads via coalesced_threads(), one leader does atomicAdd(size) and broadcasts the base via shfl: one atomic per warp (`warp-aggregated-atomics`)

- Category: `thread-sync-reduction`
- Bottleneck: `instruction-throughput`, `load-imbalance`, `lock-contention`
- Repositories: 2

Also known as: One warp-representative thread takes a work bundle with an atomic and splits it by shfl / coalesced_threads() gathers active threads so only a leader does atomicAdd(size) and broadcasts the base with shfl - one atomic per warp

## Cases

### [NVIDIA/cuda-samples](../../analyses/NVIDIA__cuda-samples.md)

- Evidence: [cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu · atomicAggInc](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu)
- Use in training: Less contention in stream compaction and variable-length output-buffer index allocation (replay buffers, sparse gather)

```
cg::coalesced_group active = cg::coalesced_threads();
if (active.thread_rank() == 0) res = atomicAdd(counter, active.size());
res = active.shfl(res, 0);
return res + active.thread_rank();
```

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- Evidence: [src/mw/device/taskgraph.cpp · TaskGraph::getWork](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/taskgraph.cpp)
- Use in training: Distribute dynamic-count work (live agents, contact pairs) with 32x fewer atomic operations
- Pitfalls: If threads per call exceed 32, switch to block level, needing two __syncthreads

```
if (lane_idx == 0)
  base_offset = cur_node->curOffset.fetch_add_relaxed(32 / num_threads_per_invocation);
base_offset = __shfl_sync(mwGPU::allActive, base_offset, 0);
int32_t thread_offset = base_offset + lane_idx / num_threads_per_invocation;
```

