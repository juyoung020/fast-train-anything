# NVIDIA/nvbench

## Overview
A CUDA kernel microbenchmark framework used by the CUB and Thrust teams. It sweeps combinations of axes (values, powers of 2, types) automatically and produces "trustworthy kernel times" with cold/hot measurement, noise-based termination and throttle discard.

## Techniques
### Cold measurement: flushing L2 (`l2-flush-before-timing`)
`detail/l2flush.cuh`: allocates a buffer of size `cudaDevAttrL2CacheSize` and does `cudaMemsetAsync` before every sample. Removes the illusion that inputs smaller than L2 exceed the HBM peak.
### Queuing launches ahead with a blocking kernel (`blocking-kernel-launch-queue`)
```cpp
while (!(*flag) && (!use_timeout || now < timeout_point)) { now = device_clock::now(); }
```
A 1-thread kernel spins on a mapped host-memory flag and blocks the stream → the launches to be measured are queued → the timer starts and the flag is released. CPU launch latency does not mix into the measurement. If the target synchronizes the device, it deadlocks → timeout and warning, `exec_tag::sync`.
### Noise-convergence termination (`noise-convergence-stopping`)
stdrel: relative standard deviation < 0.5% and total measurement ≥ 0.5 s. If that is not reached, every 16 samples it checks whether the last 64 noise values have stabilized. entropy: slope angle of the entropy of the frequency table of measurements < 0.048, R² ≥ 0.36 (sorted vector lower_bound, about 3x faster than unordered_map).
### Throttle discard (`throttle-aware-sample-discard`)
If the SM clock < base clock × threshold, the sample is discarded and it waits; if this occurs more than 3 times in a row, the wait time grows by 1.5x each time.
### Hot batching (`hot-batch-size-prediction`)
Predicts the iteration count to match the target time, with 2x growth.
### Axis sweep and throughput (`parameter-axis-sweep`, `effective-bandwidth-metric`)
`add_global_memory_reads/writes`, `add_element_count` give GB/s and peak %.

## Anti-patterns
`cudaDeviceSynchronize` inside the measured target → blocking-kernel deadlock.

## Sources
- https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/l2flush.cuh
- https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/blocking_kernel.cu
- https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/stdrel_criterion.cxx
- https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/entropy_criterion.cxx
- https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold.cu
- https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_hot.cu
