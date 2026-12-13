# Resident thread per PostUpdate system + start/end barriers (`barrier-parallel-postupdate`)

- Category: `cpu-parallel`
- Bottleneck: `launch-overhead`
- Repositories: 1

Also known as: Resident thread per PostUpdate system + start/stop barriers

## Cases

### [gazebosim/gz-sim](../../analyses/gazebosim__gz-sim.md)

- Evidence: [src/SimulationRunner.cc · postUpdateStartBarrier / postUpdateStopBarrier, parallel_postupdates policy](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/SimulationRunner.cc)
- Use in training: Parallelize read-only stages such as logging and sensor post-processing on resident threads; never spawn threads per step
- Pitfalls: Parallel only for the read-only stage (PostUpdate) — write stages stay serial (a \todo comment mentions past parallel updates were dropped)
- Pitfalls: Python systems must release the GIL

