# NVIDIA/accelerated-computing-hub — NVIDIA's official GPU programming training materials

## Overview
CUDA C++ (Thrust, CUB, libcu++), Accelerated Python, stdpar, nvmath-python, FP64 emulation, MuJoCo/Newton sim2real tutorials, GTC presentation materials. 1,065 files, mostly notebooks + Sources/Solutions.

## Techniques
- **compute-io-overlap-async**: while the GPU runs 500 steps of asynchronous computation, the host saves the previous result → the write time is hidden. The standard way to hide postprocessing (saving) behind computation.
- **pinned-host-staging**: `cuda::make_pinned_buffer`, `cuda::stream`, copy-overlap example. Corresponds to Best Practices 10.1 (pinned, non-default streams, stage-wise overlap of copy and execution).
- **layered-profiling**: NVTX ranges + nsys.
- **ozaki-int8-fp64-emulation**: FP64 → align exponents by row/column maxima → INT8 slices (bit operations) → pairwise slice IGEMM (some omitted) → anti-diagonal accumulation, FP64 conversion, scale restoration. Exercises from non-fused → partially fused → fully fused with cuBLASDx.
- **cub-block-primitives**: tile median with BlockRadixSort.

## Anti-patterns
Asynchronous copies are impossible with pageable memory (the motivation of chapter 02.04).

## Use in training
- Saving checkpoints, video and logs during rollouts happens on a host thread while the GPU continues with the next step.
- For simulation linear algebra that needs FP64 on consumer GPUs (FP64 at 1/64 rate), Ozaki emulation is a candidate.

## Sources
- https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/cuda-cpp/notebooks/02.04-Pinned-Memory/Solutions/compute-io-overlap.cpp
- https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/resources/blogs/modern_cuda_cpp_blogpost/code_steps/6_span_nvtx_cub_container_pinned_stream.cu
- https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/floating-point-emulation/notebooks/03-Ozaki-I-Emulation/03.01-UnfusedEmulation.ipynb
