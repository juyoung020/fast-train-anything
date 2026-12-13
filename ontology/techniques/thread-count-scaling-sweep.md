# Perf test sweeps threads 1..logical cores, writes steps/s to CSV as a scaling curve (`thread-count-scaling-sweep`)

- Category: `measurement`
- Bottleneck: `load-imbalance`, `measurement-error`, `thread-oversubscription`
- Repositories: 2

Also known as: Performance test automatically runs threads 1..virtual core count and writes steps/s to CSV; scalability curve / Separate the real parallel gain with sub-processes per OMP_NUM_THREADS

## Cases

### [jrouwe/JoltPhysics](../../analyses/jrouwe__JoltPhysics.md)

- Evidence: [Docs/PerformanceTest.md · -t=[num] (By default it will test 1 .. number of virtual processors)](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Docs/PerformanceTest.md)
- Use in training: Choose CPU env worker count from a scalability curve, not by guess

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- Evidence: [benchmarks/bench_sbr.py · --omp-scaling 1 2 4 16](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/bench_sbr.py)
- Use in training: Confirm real scaling of CPU environment parallelism with a thread-count sweep (removing the spin-time illusion)

