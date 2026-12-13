# Record latency split into total latency, device execution time, and queue wait, with mean, stddev, and count (`latency-split-queue-device`)

- Category: `diagnose`
- Bottleneck: `gpu-idle`, `measurement-error`
- Repositories: 1

Also known as: Record latency split into total latency, device execution time and queue wait with mean, stddev and count

## Cases

### [DEEPX-AI/dx_rt](../../analyses/DEEPX-AI__dx_rt.md)

- Evidence: [lib/include/dxrt/inference_engine.h · GetLatencyMean / GetNpuInferenceTimeMean / GetQueueWaitTimeMean](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/inference_engine.h)
- Use in training: Break inference/training step time into device execution, wait and pre/postprocessing to locate the bottleneck first
- Pitfalls: If total latency >> NPU time, the bottleneck is transfer, pre/postprocessing or queuing - NPU optimization will not help

```
double GetLatencyMean() const;
double GetNpuInferenceTimeMean() const;
double GetQueueWaitTimeMean() const;
double GetLatencyStdDev() const;
```

