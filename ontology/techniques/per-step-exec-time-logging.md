# Measure and log RK4 + control algorithm runtime (µs) every control cycle (`per-step-exec-time-logging`)

- Category: `diagnose`
- Bottleneck: `tail-latency`
- Repositories: 1

Also known as: Measure and log RK4 + control algorithm execution time (us) every control cycle

## Cases

### [andrealaffly/ACSL-flightstack](../../analyses/andrealaffly__ACSL-flightstack.md)

- Evidence: [src/control/control_callback.cpp · start_time_rk4_integration / setAlgorithmExecutionTimeMicroseconds](https://github.com/andrealaffly/ACSL-flightstack/blob/8e90bea79aaec3d81aa659b01833116d90f6193d/src/control/control_callback.cpp)
- Use in training: Continuously record per-cycle latency of real-time policy inference/control loops to watch tail latency.

```
auto duration_time_rk4_integration = std::chrono::duration_cast<std::chrono::microseconds>(
  end_time_rk4_integration - start_time_rk4_integration);
control_->setAlgorithmExecutionTimeMicroseconds(duration_time_rk4_integration);
```

