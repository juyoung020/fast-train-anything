# Infatoshi/cuda-course — freeCodeCamp CUDA course materials

## Overview
Materials for a 12-hour introductory course: C/C++ review → first kernel → profiling (nsys/ncu) → atomics → streams → cuBLAS, cuBLASLt, cuDNN → fast matmul (linked to the siboehm blog) → Triton → PyTorch extensions. Few advanced tricks, so it is partial in this area.

## Techniques
1. Layered profiling (layered-profiling): first find the system timeline and hot kernels with nsys, then analyze only those kernels with ncu. nsys stats/analyze summarizes the sqlite file, and the effect of `#pragma unroll` is checked in the PTX file. nvprof is deprecated.
2. Stream overlap (side-streams): asynchronous copies and kernels are split across several streams, with dependencies set by events.

## Anti-patterns
The cuBLASLt comparison code measures only once without warmup (the first call's handle and workspace cost get mixed in).

Evidence: https://github.com/Infatoshi/cuda-course/blob/79681bfd003d403170dd93c0436c6f2a45cb390f/
