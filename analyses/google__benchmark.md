# google/benchmark

## Overview
A C++ microbenchmark standard library. Automatic iteration-count determination, optimization barriers, repeat statistics, BigO fitting, hardware counters, noise warnings.

## Techniques
- `optimization-barrier-asm`: `asm volatile("" : "+r,m"(value) : : "memory")`: tells the compiler that the value must really exist in a register or memory, preventing result elimination. ClobberMemory only clobbers memory. Assembly-generation quality is pinned with FileCheck tests.
- `adaptive-iteration-count`: `multiplier = min_time*1.4/seconds`; if the previous run was below 10% of min_time, multiply by 10. Stops if real time exceeds 5x min_time (CPU-time mode).
- `complexity-fit-bigo`: complexity-curve coefficient and RMS with `MinimalLeastSq`.
- `perf-event-counter-groups`: PMU and per-CPU group leader.
- `noise-source-warnings`: scaling_governor check, `MaybeReenterWithoutASLR`, beware of SMT/turbo.
- `repetition-aggregate-stats`: mean/median/stddev/cv.

## Anti-patterns
A loop whose result is unused → a 0 ns benchmark.

## Sources
- https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/include/benchmark/utils.h
- https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/src/benchmark_runner.cc
- https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/src/complexity.cc
- https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/docs/reducing_variance.md
