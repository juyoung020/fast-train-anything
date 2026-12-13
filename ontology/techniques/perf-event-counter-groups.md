# Group perf_event_open counters under per-PMU/CPU group leaders, read at once, normalize by iteration count (`perf-event-counter-groups`)

- Category: `diagnose`
- Bottleneck: `cache-miss`, `instruction-throughput`, `measurement-error`
- Repositories: 2

Also known as: Group events to fit the number of hardware counters and measure simultaneously (accurate ratios) / Group perf_event_open counters under per-PMU/per-CPU group leaders, read at once, normalize by iteration count

## Cases

### [andikleen/pmu-tools](../../analyses/andikleen__pmu-tools.md)

- Evidence: [toplev.py · split_groups](https://github.com/andikleen/pmu-tools/blob/2568760ffc9394ddaa7a71f0c39930e780cf2dca/toplev.py)
- Use in training: Ratio metrics (IPC, miss rate) must measure numerator and denominator events in the same group

### [google/benchmark](../../analyses/google__benchmark.md)

- Evidence: [src/perf_counters.cc · PerfCounters::Create (groups)](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/src/perf_counters.cc), [docs/perf_counters.md · --benchmark_perf_counters](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/docs/perf_counters.md)
- Use in training: Attach CYCLES, INSTRUCTIONS and cache misses to microbenches to classify bottlenecks via IPC
- Pitfalls: If a group exceeds hardware counter count a new group leader is created (multiplexing error)

