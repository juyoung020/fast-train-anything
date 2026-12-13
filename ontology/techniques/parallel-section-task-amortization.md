# Create worker tasks once per parallel section and reuse across parallel loops (no per-loop task creation and wakeup) (`parallel-section-task-amortization`)

- Category: `thread-sync-reduction`
- Bottleneck: `latency-bound`, `launch-overhead`, `thread-oversubscription`
- Repositories: 1

Also known as: In a parallel section create the worker tasks once and reuse them across several parallel loops (removes per-loop task creation and wake-up cost)

## Cases

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- Evidence: [include/onnxruntime/core/platform/EigenNonBlockingThreadPool.h · ThreadPoolParallelSection / RunInParallelSection / SummonWorkers](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/include/onnxruntime/core/platform/EigenNonBlockingThreadPool.h)
- Use in training: For a CPU sim that runs several parallel loops within one step, wrap the whole step in one parallel section

```
//     The additional layer of parallel sections is a further way to
//     amortize costs: the work done creating the tasks can be
//     performed once, and then exploited over a series of loops.
```

