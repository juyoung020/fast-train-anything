# Real-time pacing loop logs per-step lag vs target and reports whether it was honoured, also to a sidecar (`pacing-lag-report`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `tail-latency`
- Repositories: 1

Also known as: The real-time pacing loop records the per-step delay against target and reports whether it was honoured, in the report and sidecar

## Cases

### [onurtuncer/Hemerion](../../analyses/onurtuncer__Hemerion.md)

- Evidence: [examples/common/pacing.hpp · PacingMonitor::pace / PacingReport::honoured / append_pacing_to_sidecar](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/examples/common/pacing.hpp), [tests/unit/test_pacing.cpp · test_pacing](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/tests/unit/test_pacing.cpp)
- Use in training: In real-time-constraint evaluations (e.g., a 16.67 ms control period), leave the late-step count and max delay in the result file to judge result reliability.
- Pitfalls: It sleeps to an absolute target, so if step cost is large it falls behind forever - it cannot catch up and only reports.
- Pitfalls: Startup wait time of parts is re-based with restart so it is not mixed into the delay.

