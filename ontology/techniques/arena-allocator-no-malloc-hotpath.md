# Single arena split into head (transient), temporary (scoped), tail (persistent); no runtime malloc (`arena-allocator-no-malloc-hotpath`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`, `memory-roundtrip`, `tail-latency`
- Repositories: 3

Also known as: A single arena in three regions - head (non-persistent), temporary (scoped) and tail (persistent) - with no runtime malloc / Ban malloc, new, threads, exceptions and stdlib containers in runtime code, injecting through a platform abstraction layer (PAL) / Polymorphic allocator arena (ArenaMatrix, mimalloc) + macro forbidding Eigen malloc on hot paths

## Cases

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- Evidence: [include/aligator/core/arena-matrix.hpp · ArenaMatrix](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/core/arena-matrix.hpp), [include/aligator/core/mimalloc-resource.hpp · mimalloc_resource](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/core/mimalloc-resource.hpp), [include/aligator/math.hpp · ALIGATOR_NOMALLOC_SCOPED](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/math.hpp), [tests/nomalloc.cpp · TEST_CASE("scoped")](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/tests/nomalloc.cpp)
- Use in training: Putting a no-allocation zone on the training-step hot loop and catching dynamic allocation in tests removes tail latency and allocation cost
- Pitfalls: The macro enables the Eigen allocation check only in debug builds, so there is no guarantee in release (inferred)

```
bool ParallelRiccatiSolver<Scalar>::forward(...) const {
  ALIGATOR_NOMALLOC_SCOPED;
  ALIGATOR_TRACY_ZONE_SCOPED_N("parallel_forward");
```

### [pytorch/executorch](../../analyses/pytorch__executorch.md)

- Evidence: [docs/source/portable-cpp-programming.md · Portable C++ Programming](https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/docs/source/portable-cpp-programming.md)
- Use in training: Ban allocation and exceptions in training hot-loop C++ code to remove step-latency tails

```
the code may not use:
- malloc(), free()
- new, delete
- Most stdlibc++ types; especially container types that manage their own memory
```

### [tensorflow/tflite-micro](../../analyses/tensorflow__tflite-micro.md)

- Evidence: [docs/memory_management.md · Tensor Arena](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/memory_management.md), [tensorflow/lite/micro/arena_allocator/single_arena_buffer_allocator.cc · SingleArenaBufferAllocator](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/tensorflow/lite/micro/arena_allocator/single_arena_buffer_allocator.cc)
- Use in training: Split training buffers into three regions by lifetime and reuse them without fragmentation
- Pitfalls: Per-region actual usage must be recorded with RecordingMicroAllocator to fit the arena size without waste

```
|  HEAD  |<--  TEMPORARY    -->|                    TAIL                       |
* Lowest Address                                               Highest Address *
```

