# pytorch/kineto (libkineto)

## Overview
The GPU timeline collector of `torch.profiler`. It receives CUPTI (NVIDIA), rocprof (AMD) and XPUPTI (Intel) activity records, links them to CPU operators, and outputs Chrome trace JSON. Frozen on 2026-09-24, moving into PyTorch core.

## Speed claims
None.

## Techniques
### Asynchronous activity buffers (`async-activity-buffer-tracing`)
`CuptiActivityApi.cpp`: `kBufSize = 4MB` (CUPTI recommends 1–10MB), maximum number of buffers = 1 + 128MB/4MB. When CUPTI asks for a buffer through `bufferRequested` it is handed over as a unique_ptr and moved to the ready map in `bufferCompleted`. There is no synchronous recording on the step path. Uses the `CONCURRENT_KERNEL` kind to avoid kernel serialization. Device-side buffers 3.2MB × a pool of 20 (`kDefaultCuptiDeviceBufferSize`).
### Warm-up + short active window (`profiler-warmup-active-window`)
Default warm-up 5 s, active 500 ms, and iteration-based (`ACTIVITIES_WARMUP_ITERATIONS`, `PROFILE_START_ITERATION_ROUNDUP`) is also supported: ranks start at the same iteration boundary.
### Remote trigger (`on-demand-trace-trigger`)
ConfigLoader reads the configuration every 5 s and starts tracing on running jobs (dynolog integration).
### Correlation linking (`cpu-gpu-correlation-linking`)
GPU kernels are attributed to operators with the launch API's correlation id and the external correlation (PyTorch operator id), and spans are computed per stream. Broken GPU timestamps are filtered.

## Verification
libkineto/test unit tests.

## Anti-patterns
A long window → exceeds 128MB and the tail is cut off. Using the non-concurrent KERNEL kind changes what is being measured.

## Sources
- https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/CuptiActivityApi.cpp
- https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/Config.cpp
- https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/GenericActivityProfiler.cpp
