# Record only a short active window after warmup (time, iters), aligning ranks by rounding the start iteration (`profiler-warmup-active-window`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `memory-capacity`
- Repositories: 1

Also known as: Record only a short active window after a warmup interval (time and iterations), with the start iteration rounded to align ranks

## Cases

### [pytorch/kineto](../../analyses/pytorch__kineto.md)

- Evidence: [libkineto/src/Config.cpp · kDefaultActivitiesWarmupDurationSecs, kActivitiesWarmupIterationsKey, kProfileStartIterationRoundUpKey](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/Config.cpp), [libkineto/src/GenericActivityProfiler.cpp · profileWarmupDuration_ (insufficient time for warmup)](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/GenericActivityProfiler.cpp)
- Use in training: Skip the first training iterations (compilation, cache allocation) and record only a few steady-state steps, with multiple ranks starting at the same iteration boundary
- Pitfalls: If warmup time is insufficient, tracing does not start at all (only noted in the log)

```
constexpr milliseconds kDefaultActivitiesProfileDurationMSecs(500);
constexpr int64_t kDefaultActivitiesMaxGpuBufferSize(128 * 1024 * 1024);
constexpr seconds kDefaultActivitiesWarmupDurationSecs(5);
```

