# In periodic executors sleep for long waits and yield-spin for the final 1 ms to keep precise periods (`hybrid-sleep-spin-timer`)

- Category: `launch-sync`
- Bottleneck: `tail-latency`
- Repositories: 1

Also known as: In the periodic executor, sleep for long waits and yield-spin the final 1 ms to hold a precise period

## Cases

### [iamaisim/ProjectAirSim](../../analyses/iamaisim__ProjectAirSim.md)

- Evidence: [core_sim/src/clock.cpp · ScheduledExecutor::SleepFor, ExecutorLoop](https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/core_sim/src/clock.cpp)
- Use in training: Pacing HIL/real-time control loops. For training collection, disabling real-time pacing entirely comes first
- Pitfalls: Spin section occupies a core; CPU contention with many parallel envs
- Pitfalls: sleep_time_ave_ is not atomic (intentional, debug only)

```
const TimeNano long_sleep_thresh = 1'000'000;
if (delay_nanos >= long_sleep_thresh)
  std::this_thread::sleep_for(std::chrono::nanoseconds(delay_nanos - long_sleep_thresh));
while ((RealNanos() - start) < delay_nanos) std::this_thread::yield();
```

