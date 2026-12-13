# One persistent block per SM (__launch_bounds__(WORKER_NUM_THREADS,1)) (`persistent-megakernel-taskgraph`)

- Category: `kernel-structure`
- Bottleneck: `gpu-idle`, `host-sync`, `launch-overhead`, `low-occupancy`, `memory-bandwidth`
- Repositories: 4

Also known as: Fuse an entire LLM decode layer (RMSNorm, w13, w2, attention) into one megakernel/fused GEMV / One persistent block per SM (__launch_bounds__(WORKER_NUM_THREADS,1)) - roles of worker/scheduler split by blockIdx, running the whole task graph in a single kernel launch / Persistent megakernel + device task-graph scheduler / Whole-model decode step as one persistent Triton kernel (MegaTritonKernel)

## Cases

### [ByteDance-Seed/Triton-distributed](../../analyses/ByteDance-Seed__Triton-distributed.md)

- Evidence: [docs/getting-started/megakernel/megakernel.md · mega_triton_kernel](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/docs/getting-started/megakernel/megakernel.md)
- Effect: claim: Qwen3-8B TP8 H800 decode 5.49ms (cudagraph) -> 3.33ms; source: docs/getting-started/megakernel/megakernel.md; conditions: batch 1, ctx 512
- Use in training: Removes kernel-boundary bubbles in small-batch decode of RL rollouts.

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- Evidence: [12_megakernel/README.md · End2end decode benchmark / MLP Benchmark](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/12_megakernel/README.md), [12_megakernel/mlp_gemv_cuda_v1.cu · fused GEMV](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/12_megakernel/mlp_gemv_cuda_v1.cu)
- Effect: claim: 'M=1 MLP: eager 22.26us → CUDA GEMV 15.40us(5090), H200 62.61 → 11.65us'; source: 12_megakernel/README.md; conditions: N=3072, K=1024
- Use in training: Fuse small-batch RL policy inference (action selection) into one kernel instead of per-layer kernels to remove launches and HBM round trips
- Pitfalls: When compute grows (e.g. M=256) the fusion gain vanishes or reverses (5090 Triton fused 48.61us > eager 47.35us)

### [mirage-project/mirage](../../analyses/mirage-project__mirage.md)

- Evidence: [include/mirage/persistent_kernel/persistent_kernel.cuh · persistent_kernel / execute_worker / execute_scheduler](https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/include/mirage/persistent_kernel/persistent_kernel.cuh)
- Effect: claim: LLM inference latency reduced 1.2x-6.7x; source: README.md; conditions: not stated
- Use in training: The ultimate form for cases with many short kernels, like small policy-network inference and environment steps, removing launch and boundary synchronization
- Pitfalls: Unless the block count is a multiple of the worker count there is tail latency (README recommendation)
- Pitfalls: On sm90, launching workers before printf initialization hangs - set it up first in init_kernel

```
__global__ __launch_bounds__(WORKER_NUM_THREADS, 1) void persistent_kernel(RuntimeConfig config) {
  if (blockIdx.x < config.num_workers) {
    execute_worker(config);
  } else {
    execute_scheduler(config, -(SCHEDULERS_PER_BLOCK * config.num_workers));
  }
}
```

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- Evidence: [src/mw/device/megakernel_impl.inl · megakernelImpl](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/megakernel_impl.inl), [src/mw/device/taskgraph.cpp · TaskGraph::getWork](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/taskgraph.cpp)
- Use in training: Do the dozens of small stages of an environment step with 1 launch instead of dozens of kernels, with inter-node dependencies via device atomic counters
- Pitfalls: Since all systems are one kernel, the system using the most registers decides the overall occupancy
- Pitfalls: Between nodes there is a wait on global progress (cur_node_idx_), so many short nodes waste spin (__nanosleep)

```
while (true) {
  WorkerState s = taskgraph.getWork(&node_data,&func_id,&node_id,&off);
  if (s == Exit) break;
  if (s == Loop) { __nanosleep(0); continue; }
  if (s == Run) dispatch(func_id, node_data, off);   // switch(func_id)
  taskgraph.finishWork(lane_executed);
}
```

