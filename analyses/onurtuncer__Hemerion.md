# onurtuncer/Hemerion

## Overview
A C++23 GNC firmware framework targeting STM32 and FreeRTOS. The same source is built as Renode SWIL, HWIL, and FMI 2.0/3.0 co-simulation (x86 shared library). Sensor models are accurate down to the register level and answer real drivers over a shared-memory SPI/I2C bus. Relevance partial: it does not directly contribute to training speed. What is worth noting is shared-memory synchronization between processes, Windows timer pitfalls, pacing measurement, and a deterministic Monte Carlo batch design. modules/gnc, actuators and datalogger are empty.

## Speed claims table
| Claim | Source | Hardware | Value | Caution |
|---|---|---|---|---|
| 10 seeds x 200 s runs in 23~47 min | step10-monte-carlo.yml | GitHub hosted ubuntu | 0.7~1.4 s wall clock per 1 s of simulation | Only a record of the current cost, not an improvement figure. The plant FMU cost dominates |
| ~400 ms flight-computer loop because of the Windows default tick | pacing.hpp comment | Windows | ~400 ms | No number after applying 1 ms resolution |

## Techniques
- **spin-then-sleep-worker-wait** (new): shared-memory bus polling spins 256 times with yield and only then moves to a 50 us sleep (`i2c_shm_link.cpp::backoff`). If the peer is running it responds in us, and when idle it uses no core.
- **acquire-release-phase-handshake** (new): an SPSC transaction exchanging a single atomic phase (posted / complete / shutdown) with acquire/release, with no mutex.
- **windows-timer-resolution-1ms** (new): `ScopedTimerResolution` calls timeBeginPeriod(1). With the default 15.6 ms tick, the 50 us backoff stretches to one tick, slowing the loop to ~400 ms, and barometer registers were overwritten between polls. The setting is per process, so every process on the bus must call it itself.
- **pacing-lag-report** (new): `PacingMonitor` sleeps until an absolute target time and records per-step lag, the number of late steps and the maximum lag. The result is appended to the sidecar .config along with whether it was honoured. The component start-up wait is subtracted from the lag by re-anchoring with restart.
- **unpaced-lockstep-seed-batch** (new): Monte Carlo runs in lockstep with --rtf 0, so the result is a function of the seed alone. Both the sensor seed and the turbulence seed derive from the single seed N.
- **fixed-capacity-buffers** (reused): statically allocated `MemoryPool<T, Capacity>` and `QueueRegistry` (error code when full).

## Verification and measurement
- tests/unit: pacing (tested deterministically by injecting the clock as an argument), log contract, batch aggregation script tests.
- tests/swil: drives the firmware on Renode with pytest.
- CI: sanitizers, clang-tidy, IWYU, Linux/Windows/ARM cross builds.
- Monte Carlo judging: ANEES with a chi-square band, NIS per measurement (judge_navigation.py). The verdicts are only reported and do not fail CI.

## Anti-patterns
- With sleep-based polling at the Windows default timer resolution, latency explodes in tick units.
- The GPS FMU's fixed UDP port and the shared-memory default name prevent running seeds in parallel on one host. So it is parallelized only through a GitHub job matrix.
- Even on Linux CI, 9 of 20 case-11 seeds could not keep real time (scale 1.03~1.36). Absolute-target pacing cannot catch up.

## Sources
- https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/sim/i2c_shm/src/i2c_shm_link.cpp
- https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/examples/common/pacing.hpp
- https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/scripts/run_navigation_batch.py
- https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/.github/workflows/step10-monte-carlo.yml
- https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/modules/rtos_core/include/hemerion/rtos_core/memory_pool.h
- https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/modules/rtos_core/src/queue_registry.cpp
- https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/README.md
