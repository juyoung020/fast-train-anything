# tensorflow/tflite-micro analysis

## Overview
A TFLite interpreter for MCUs. With no dynamic allocation, everything is laid out inside a single byte array given by the user (the tensor arena). Commit `dfa2fe5`.

## Speed claims
None.

## Techniques
1. **Greedy memory planner** (`memory_planner/greedy_memory_planner.cc::CalculateOffsetsIfNeeded`). Each buffer has (size, first use, last use). Buffers with offline offsets go first, and the rest, in descending size order, go into the first gap among simultaneously live buffers. Large ones go in first so small ones do not fragment the gaps.
2. **Offline planning** (`docs/offline_memory_plan.md`). Offsets computed by a host tool are supplied as metadata or a C struct. When used, the GreedyMemoryPlanner symbol drops out and the binary also gets smaller.
3. **head/temporary/tail arena** (`docs/memory_management.md`). Persistent allocations go from the top end downward, and the shared activations are one block at the bottom end.
4. **Optimization merge rule** (`docs/optimized_kernel_implementations.md`). Optimizations without benchmarks are rejected, and the reference kernels are deliberately slow and simple.

## Verification and measurement
Optimized kernels share the reference kernel tests. Usage per region is recorded with RecordingMicroAllocator.

## Sources
- https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/tensorflow/lite/micro/memory_planner/greedy_memory_planner.cc
- https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/tensorflow/lite/micro/memory_planner/greedy_memory_planner.h
- https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/memory_management.md
- https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/offline_memory_plan.md
- https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/optimized_kernel_implementations.md
