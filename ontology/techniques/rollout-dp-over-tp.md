# Rollout: lower TP, more replicas (DP) for throughput, gpu_memory_utilization 0.5-0.7 (`rollout-dp-over-tp`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `kv-cache-memory`
- Repositories: 1

Also known as: For rollouts, reduce TP and increase replicas (DP) to prioritize throughput, with gpu_memory_utilization 0.5-0.7

## Cases

### [verl-project/verl](../../analyses/verl-project__verl.md)

- Evidence: [docs/perf/perf_tuning.rst · Rollout Generation Tuning](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/perf_tuning.rst)
- Use in training: In RL where the generation stage dominates, raise the number of concurrent decoding requests
- Pitfalls: CUDA graph memory cannot be offloaded to the CPU so it stays on the GPU even during actor updates -> keep cudagraph_capture_sizes small
- Pitfalls: The definition of gpu_memory_utilization differs per engine (vLLM relative to total, SGLang relative to free) so copying it as is causes OOM

