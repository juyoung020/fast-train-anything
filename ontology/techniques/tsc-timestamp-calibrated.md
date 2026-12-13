# Read invariant TSC (rdtsc/cntvct) directly, calibrate scale and min resolution against wall clock at startup (`tsc-timestamp-calibrated`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Read the invariant TSC (rdtsc/cntvct) directly and calibrate scale and minimum resolution against the wall clock at startup

## Cases

### [wolfpld/tracy](../../analyses/wolfpld__tracy.md)

- Evidence: [public/client/TracyProfiler.hpp · Profiler::GetTime](https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyProfiler.hpp), [public/client/TracyProfiler.cpp · Profiler::CalibrateTimer, Profiler::CalibrateDelay](https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyProfiler.cpp)
- Use in training: For CPU-side environment-step and data-preprocessing micro-instrumentation, use TSC instead of chrono for a few ns of overhead
- Pitfalls: CPUs without an invariant TSC fall back to QPC/clock_gettime (slow)
- Pitfalls: Uses a nopl-prefixed sequence so tools like rr do not patch rdtsc
- Pitfalls: Blocks compiler reordering with atomic_signal_fence

```
if( HardwareSupportsInvariantTSC() ) return int64_t( __rdtsc() );
...
std::this_thread::sleep_for( std::chrono::milliseconds( 200 ) );
m_timerMul = double( dt ) / double( dr );          // ns per tick
for( int i=0; i<Iterations * 10; i++ ) { dti = GetTime()-GetTime(); mindiff = min(...) }
```

