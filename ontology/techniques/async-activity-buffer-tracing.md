# Receive CUPTI activity records in fixed-size async buffers to minimize instrumentation overhead (`async-activity-buffer-tracing`)

- Category: `diagnose`
- Bottleneck: `host-sync`, `measurement-error`
- Repositories: 1

## Cases

### [pytorch/kineto](../../analyses/pytorch__kineto.md)

- Evidence: [libkineto/src/CuptiActivityApi.cpp · CuptiActivityApi::bufferRequested, bufferCompleted, kBufSize](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/CuptiActivityApi.cpp)
- Use in training: Even when building your own instrumentation, accumulate events in a ring buffer and drain outside the step to minimize observation effect
- Pitfalls: Collection stops when the maximum buffer (default 128MB) is exceeded - a long capture window loses the tail
- Pitfalls: CUPTI_ACTIVITY_KIND_KERNEL (non-concurrent) serializes kernels and changes timing, so CONCURRENT_KERNEL is used
- Pitfalls: The bufferCompleted callback takes the same mutex, so holding the lock during flush deadlocks

```
// 4MB: so buffers are not continually created in networks with many small memcpys. CUPTI recommends 1-10MB
constexpr size_t kBufSize(4 * 1024 * 1024);
if (allocatedGpuTraceBuffers_.size() >= maxGpuBufferCount_) { ... terminating tracing }
CUPTI_CALL(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
```

