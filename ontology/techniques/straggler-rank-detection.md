# Per-rank section-time heatmap with CUDA event timers; remove slow hosts (0.5%) and software stragglers such as GC (`straggler-rank-detection`)

- Category: `diagnose`
- Bottleneck: `load-imbalance`, `straggler`
- Repositories: 3

Also known as: Compare the same matmul throughput across GPUs within a node to find a slow GPU / Find slow ranks from start-time deviation of the dominant comm kernel / Per-rank section-time heatmaps with CUDA event timers, removing slow hosts (0.5%) and software stragglers such as GC

## Cases

### [facebookresearch/HolisticTraceAnalysis](../../analyses/facebookresearch__HolisticTraceAnalysis.md)

- Evidence: [hta/analyzers/straggler.py · _compute_normalized_start_time_of_significant_comm_kernels](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/straggler.py)
- Use in training: First-line metric for finding per-rank dataloader or thermal throttling issues in multi-GPU RL/LLM training
- Pitfalls: Assumes blocking collectives all end at the same time; the rank that starts late is the culprit

```
# 1) only comm kernels over 1% of mean iteration time, 2) last kernel per stream,
# 3) use start time of the stream-kernel pair with the largest cross-rank stddev as the metric
comm_op_ids = [sym_map[s] for s in sym_table if s.startswith("ncclKernel")]
```

### [ref/bytedance](../../analyses/ref__bytedance.md)

- Evidence: [https://arxiv.org/abs/2402.15627 · Straggler](https://arxiv.org/abs/2402.15627)
- Effect: claim: Removing slow hosts +0.7% MFU; source: https://arxiv.org/abs/2402.15627; conditions: ''
- Use in training: At large scale the slowest rank decides everything.
- Pitfalls: Python GC misaligns the reduce-scatter timing - manual GC

### [stas00/ml-engineering](../../analyses/stas00__ml-engineering.md)

- Evidence: [compute/accelerator/benchmarks/gpu-straggler-finder.py · gpu-straggler-finder](https://github.com/stas00/ml-engineering/blob/7b17635e552bbdb6625509951bd1f8afc9900676/compute/accelerator/benchmarks/gpu-straggler-finder.py)
- Use in training: Before multi-GPU training, check per-GPU measured TFLOPS deviation and exclude bad GPUs

