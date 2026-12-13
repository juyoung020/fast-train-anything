# Discard samples when SM clock drops below a threshold of base clock and wait to recover (exponential backoff) (`throttle-aware-sample-discard`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Discard the sample and wait for recovery (exponential growth) if the SM clock is below a threshold relative to base clock

## Cases

### [NVIDIA/nvbench](../../analyses/NVIDIA__nvbench.md)

- Evidence: [nvbench/detail/measure_cold.cu · measure_cold_base::record_measurements (has_throttled, m_dynamic_throttle_recovery_delay)](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold.cu)
- Use in training: When comparing long training speeds, record the GPU clock too and exclude intervals where the clock dropped
- Pitfalls: Laptop and consumer GPUs may discard most samples due to thermal throttling, giving a timeout warning

```
if (m_gpu_frequency.has_throttled(default_clock_rate, m_throttle_threshold)) {
  if (m_throttle_discard_count > 2)
    m_dynamic_throttle_recovery_delay += std::min(m_dynamic_throttle_recovery_delay * 1.5f, ...);
  ... sleep(recovery_delay); m_throttle_discard_count += 1; }
```

