# Greedy fusion prioritized by estimated runtime saved (unfused-fused) when fusing a producer into all consumers, updating neighbor priorities dynamically (`cost-model-priority-fusion`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-bandwidth`, `memory-roundtrip`
- Repositories: 1

Also known as: Greedy fusion prioritized by the expected execution time saved (unfused-fused) when a producer is fused into all consumers, with neighbor priorities updated dynamically

## Cases

### [openxla/xla](../../analyses/openxla__xla.md)

- Evidence: [xla/backends/gpu/hlo/transforms/fusion/priority_fusion.cc · PriorityFusionQueue / CalculatePriorityForIneligibleProducerAsync](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/transforms/fusion/priority_fusion.cc)
- Use in training: JAX training steps are handled automatically by this pass - on the user side, avoid broadcasts before big ops to keep the fusion gain
- Pitfalls: A negative priority means no fusion - for producers with high recompute cost (a big op after a broadcast), duplicating fusion loses
- Pitfalls: Priority computation runs asynchronously in parallel on a thread pool (compile time) and results are reused through fusion_analysis_cache

```
// the priority of a producer is the benefit in
// performance when fusing it to all of its fusible users. We greedily pick the
// max-benefit producer to fuse, and update the estimated benefits of the fused
// nodes and their operands.
return run_times.time_unfused - run_times.time_fused;
```

