# Check/set turbo off, SMT off, isolcpus, C-states, fixed GPU application clocks, and log throttle reasons (`machine-noise-control`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Check and set turbo off, SMT off, isolcpus, C-state and a fixed GPU application clock, and record throttle reasons

## Cases

### [pytorch/benchmark](../../analyses/pytorch__benchmark.md)

- Evidence: [torchbenchmark/util/machine_config.py · set_intel_no_turbo_state, set_hyper_threading, get_isolated_cpus, set_nvidia_graphics_clock, get_nvidia_throttle_reasons](https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/torchbenchmark/util/machine_config.py)
- Use in training: Leave throttle reasons with training-speed records to filter out thermal and power-limited intervals
- Pitfalls: Fixing clocks low (e.g., 900 MHz) lowers absolute performance but raises reproducibility - for relative comparison

```
queries = ["gpu_idle", "applications_clocks_setting", "sw_power_cap", "hw_slowdown",
           "hw_thermal_slowdown", "hw_power_brake_slowdown", "sw_thermal_slowdown", "sync_boost"]
query_str = ",".join(["clocks_throttle_reasons." + q for q in queries])
```

