# After GIL release, each concurrent call borrows a scratch buffer from a pool and returns it (zero steady-state allocation) (`scratch-object-reuse`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `memory-capacity`, `python-overhead`
- Repositories: 2

Also known as: After releasing the GIL, each concurrent call borrows a scratch buffer from a pool and returns it (zero allocation in steady state) / Reuse hot-loop temporary objects (mutable coordinates)

## Cases

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- Evidence: [core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java · mutableCoordA/mutableCoordB/mutableCoordC](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java), [core/src/main/java/info/openrocket/core/simulation/RK6SimulationStepper.java · step (toImmutable after an addScaled chain)](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/RK6SimulationStepper.java)
- Use in training: In JVM and Python sims, replacing small per-step vector allocations with pre-made mutable buffers reduces GC pressure (inferred).
- Pitfalls: Per-step status.clone() and toImmutable() allocations still remain, so the effect is partial

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- Evidence: [packages/pybamm-rust/pybamm-python/src/scratch_pool.rs · scratch pool](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-python/src/scratch_pool.rs)
- Use in training: Reuse per-thread work buffers in multithreaded environment steps

```
/// A call takes an item from the pool, or makes one when the pool is empty or locked
/// by another call, and returns it afterwards, so a steady-state call does not allocate.
```

