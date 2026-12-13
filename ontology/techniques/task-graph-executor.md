# Order CPU parallel work and GPU kernels with a Taskflow task graph (for_each_index, condition nodes) (`task-graph-executor`)

- Category: `cpu-parallel`
- Bottleneck: `launch-overhead`, `load-imbalance`
- Repositories: 1

Also known as: Taskflow task graph (for_each_index, condition nodes) for CPU parallelism and GPU kernel sequencing

## Cases

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- Evidence: [vlm/backends/cpu/src/vlm_backend_cpu.cpp · lhs_assemble (graph.for_each_index wing_pass/last_row/wake_pass, condition)](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cpu/src/vlm_backend_cpu.cpp), [vlm/backends/cuda/src/vlm_backend_cuda.cu · lhs_assemble (kernel_influence launch order + condition loop via tf::Taskflow)](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/src/vlm_backend_cuda.cu)
- Use in training: Expressing CPU sim steps with inter-stage dependencies as a task graph lets the thread pool run them in parallel in dependency order.
- Pitfalls: On the GPU side Taskflow is used for the host to issue kernels in order - not CUDA Graph capture (inferred)

