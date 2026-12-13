# FluidsBench/fluidsbench-submission

## Overview
A repository of submission rules for CFD surrogate-model benchmarks. What is worth seeing is the timing protocol defined in `METHODOLOGY.md`.

## Speed claims
None. It is a repository that defines a protocol.

## Techniques
- **complete-case-throughput-protocol**
  - The headline metric is complete cases per second.
  - The timer starts before preprocessing and the H2D transfer begin.
  - The measured interval includes normalization, feature computation, all chunks, inverse transform, return of results to the host, and synchronization.
  - Caching preprocessing results between iterations to reduce work is prohibited.
- **allocated-device-seconds-incl-idle**
  - Device-seconds sum the time actually allocated, including idle devices.
  - Idle intervals and retries must be explained.
- **setup-warmup-outside-timer**
  - Load, compile and warmup are excluded from the measurement and reported separately.
  - Precision, batch, number of warmups and versions must be declared.
- **bench-record-provenance**
  - Record the checkpoint SHA-256 and the selection rule fixed before evaluation.
  - State the exact parameter count.
  - The accelerator must not be written down by guesswork.

## Anti-patterns (what the protocol blocks)
- Claiming throughput by timing only the kernel
- Caching the preprocessing in advance
- Computing device cost as peak usage × time

## Use in training
A model for RL and training throughput reporting protocols. Preprocessing and postprocessing must be inside the boundary for the real bottleneck to show up.

## Sources
- https://github.com/FluidsBench/fluidsbench-submission/blob/b5c75604fdb9ad8bf0654dba8c28e146ef3d62af/METHODOLOGY.md
