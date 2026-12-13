# Pin parallel benchmarks to one core type (P/E) with one thread per core (`pin-threads-same-core-type`)

- Category: `measurement`
- Bottleneck: `load-imbalance`, `measurement-error`
- Repositories: 2

Also known as: Pin parallel benchmarks to the same core type (P/E), with 1 thread per core / Place threads only on P-cores with OMP_PLACES

## Cases

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- Evidence: [doc/advanced-user-guide.md · Using only performance cores (Intel performance hybrid architectures)](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/doc/advanced-user-guide.md)
- Use in training: Pin CPU parallel training/sim to same-performance cores with OMP_PLACES/affinity
- Pitfalls: If a thread lands on an E-core, the parallel region is tied to the slowest thread

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- Evidence: [benchmark/README.md · ## Parallel benchmarks](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/benchmark/README.md), [benchmark/timings-parallel.cpp · ->UseRealTime()](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/benchmark/timings-parallel.cpp)
- Use in training: When measuring CPU-parallel environment throughput, check core types with lscpu and pin only to the same type so variance is small and comparison fair
- Pitfalls: On a hybrid CPU (i9 P/E cores) results get distorted when threads land on E cores

