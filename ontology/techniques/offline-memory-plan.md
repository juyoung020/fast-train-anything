# Compile-time static block memory plan (StaticPlanBlockMemory), hoisted global buffer allocation, free after last use (`offline-memory-plan`)

- Category: `memory-layout`
- Bottleneck: `developer-time`, `launch-overhead`, `memory-capacity`
- Repositories: 2

Also known as: Compile-time static block memory planning (StaticPlanBlockMemory), hoisting global buffer allocations, and freeing after last use / Put tensor offsets computed on the host into model metadata or a C struct to remove the runtime planner

## Cases

### [mlc-ai/mlc-llm](../../analyses/mlc-ai__mlc-llm.md)

- Evidence: [python/mlc_llm/compiler_pass/pipeline.py · StaticPlanBlockMemory, LiftTIRGlobalBufferAlloc, KillAfterLastUse](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/pipeline.py), [python/mlc_llm/compiler_pass/estimate_memory_usage.py · AttachMetadataWithMemoryUsage](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/estimate_memory_usage.py)
- Use in training: Plan the intermediate buffers of the step loop at compile time to remove per-step allocation and make CUDA Graph recording possible
- Pitfalls: Dynamic shapes need a known upper bound (symbol range) for static planning

### [tensorflow/tflite-micro](../../analyses/tensorflow__tflite-micro.md)

- Evidence: [docs/offline_memory_plan.md · NonPersistentMemoryPlannerShim](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/offline_memory_plan.md), [docs/memory_management.md · Offline planned tensor allocations](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/memory_management.md)
- Use in training: Compute the fixed-shape rollout buffer layout at build time and bake it into the binary
- Pitfalls: Experimental feature - the plan must be rebuilt if the model graph changes

```
For each non-constant tensor ... a byte offset to the start of the head section
of the memory arena is given. -1 indicates that the tensor will be allocated at
runtime by the GreedyMemoryPlanner. The offline plan is permitted to overlap buffers
```

