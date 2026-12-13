# Spin-wait for GPU completion instead of blocking sync (cudaEventBlockingSync, thread sleeps), removing wakeup latency for short kernels (measurement default) (`spin-wait-event-sync`)

- Category: `thread-sync-reduction`
- Bottleneck: `host-sync`, `latency-bound`, `measurement-error`
- Repositories: 1

Also known as: Wait for GPU completion with a spin wait instead of a blocking sync (cudaEventBlockingSync, thread sleeps) - removes wake-up latency for short kernels (measurement default)

## Cases

### [NVIDIA/TensorRT](../../analyses/NVIDIA__TensorRT.md)

- Evidence: [samples/trtexecCommon/sampleInference.cpp · TrtCudaEvent(!inference.spin)](https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleInference.cpp), [samples/trtexecCommon/sampleOptions.cpp · InferenceOptions::parse (--noSpinWait)](https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleOptions.cpp)
- Use in training: Use spin sync for latency-sensitive small policy-inference loops and blocking sync when rollouts keep the CPU busy
- Pitfalls: Spinning occupies one CPU core at 100% - competing for cores with CPU env workers can make it slower

```
// Spin wait is now enabled by default (--useSpinWait behavior).
// CUDA graph is now enabled by default (--useCudaGraph behavior).
std::ranges::generate(eventsAtDepth, [&] { return std::make_unique<TrtCudaEvent>(!inference.spin); });
```

