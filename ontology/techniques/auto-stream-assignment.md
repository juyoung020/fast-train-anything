# Topologically sort the operator graph, assign streams only to GPU-contributing nodes, reuse producer streams (minimal sync) (`auto-stream-assignment`)

- Category: `launch-sync`
- Bottleneck: `gpu-idle`, `host-sync`
- Repositories: 1

Also known as: Topologically sort the operator graph, assign streams only to GPU-contributing nodes and reuse producer streams (minimizing synchronization)

## Cases

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- Evidence: [dali/pipeline/executor/executor2/stream_assignment.h · StreamAssignment (gpu_contributor, ready stream set)](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/pipeline/executor/executor2/stream_assignment.h)
- Use in training: Reduce stream and event counts of multi-GPU preprocessing stages through graph analysis

