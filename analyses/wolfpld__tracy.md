# wolfpld/tracy

## Overview
A nanosecond-resolution instrumentation (zones) + sampling hybrid profiler. Direct support for C/C++/Python/Fortran, GPU zones for CUDA, Vulkan, D3D12, OpenCL and Metal, and records locks, memory allocations and context switches.

## Speed claims
No numbers inside the repository (the manual PDF is a release asset).

## Techniques
### TSC timestamps + calibration (`tsc-timestamp-calibrated`)
`Profiler::GetTime()` reads `__rdtsc()` (x86) / `cntvct_el0` (ARM64) / `mach_absolute_time` directly if the TSC is invariant. `CalibrateTimer` derives the ns/tick ratio by comparing with chrono before and after a 200 ms sleep, and `CalibrateDelay` reports as the resolution the minimum difference over 500 thousand consecutive GetTime calls. `atomic_signal_fence` blocks compiler reordering.

### Per-thread lock-free queue (`per-thread-lockfree-event-queue`)
```cpp
auto __token = tracy::GetToken();               // thread-local producer token
auto item = __token->enqueue_begin( __magic );  // slot pointer
MemWrite( &item->zoneBegin.time, Profiler::GetTime() );
__tail.store( __magic + 1, std::memory_order_release );
```
Zone entry cost = a TSC read + memcpy of a few slots + a release store. If not connected, the zone itself is skipped.

### Background LZ4 (`background-lz4-stream-compression`)
The collection thread compresses `TargetFrameSize` frames with `LZ4_compress_fast_continue`, using the previous frame as a dictionary in a 3x ring buffer.

### GPU-CPU clock regression (`gpu-cpu-clock-regression`)
`TracyCUDA.hpp::IncrementalRegression`: accumulate pairs of CUPTI timestamps and the Tracy clock in Welford style, and convert with the slope and intercept of a Deming regression. Drift correction.

## Anti-patterns
With TRACY_FIBERS, a global serial queue (lock).

## Use in training
Use as is to instrument C++/Rust environment simulations and data loaders (Rust bindings exist), on one timeline with the GPU segment of policy inference.

## Sources
- https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyProfiler.hpp
- https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyProfiler.cpp
- https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyScoped.hpp
- https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/tracy/TracyCUDA.hpp
