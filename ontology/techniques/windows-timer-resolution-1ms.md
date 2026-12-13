# timeBeginPeriod(1) for the process lifetime to raise Windows sleep resolution from 15.6 ms to 1 ms (`windows-timer-resolution-1ms`)

- Category: `thread-sync-reduction`
- Bottleneck: `latency-bound`, `tail-latency`
- Repositories: 1

Also known as: Set the Windows sleep resolution from 15.6 ms to 1 ms with timeBeginPeriod(1) for the process lifetime

## Cases

### [onurtuncer/Hemerion](../../analyses/onurtuncer__Hemerion.md)

- Evidence: [examples/common/pacing.hpp · ScopedTimerResolution](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/examples/common/pacing.hpp)
- Use in training: If sleep- and polling-based multi-process rollouts and viewers on Windows are strangely slow, check the timer resolution first.
- Pitfalls: Since Windows 10 2004 it is a per-process setting, so every process attached to the bus must call it itself.
- Pitfalls: Use an extern declaration instead of windows.h to avoid macro pollution.

```
active_ = (timeBeginPeriod(kPeriodMs) == 0U);  // TIMERR_NOERROR
```

