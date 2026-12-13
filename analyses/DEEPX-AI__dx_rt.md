# DEEPX-AI/dx_rt analysis

## Overview
DEEPX NPU runtime (DX-RT) C++ source + examples. A service daemon (dxrt_service) schedules requests from multiple processes. Commit `9b815ef`.

## Techniques
1. **Asynchronous submission + callback + bufferCount** (`inference_engine.h`, `inference_option.h`, `examples/cpp/run_async_model_bufcount`).
2. **NPU core binding**: 7 BOUND_OPTION values, device list.
3. **Latency breakdown**: latency / NPU time / queue wait, mean and standard deviation.
4. **useORT**: operations unsupported by the NPU run as ORT CPU tasks.

## Anti-patterns
- CircularBuffer takes a mutex on every operation (suspected contention).

## Use in training
Board inference: RunAsync + callback + sufficient bufferCount, and the callback only enqueues. Pin a core per model. Record time in three components.

## Sources
- https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/inference_engine.h
- https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/inference_option.h
- https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/examples/cpp/run_async_model_bufcount/run_async_model_bufcount.cpp
- https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/circular_buffer.cpp
