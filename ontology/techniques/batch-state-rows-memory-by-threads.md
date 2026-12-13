# mjBatch: sim state as nsim x nstate row table, mjData per thread (memory scales with threads), bitwise identical to serial loop (`batch-state-rows-memory-by-threads`)

- Category: `memory-layout`
- Bottleneck: `correctness-risk`, `memory-capacity`
- Repositories: 1

Also known as: mjBatch keeps sim state as an nsim x nstate row table, mjData per thread (memory ∝ threads), results bit-identical to the serial loop regardless of thread count

## Cases

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- Evidence: [include/mujoco/mjbatch.h · mjb_makeBatch / mjb_state / mjb_output](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/include/mujoco/mjbatch.h), [doc/programming/simulation.rst · Batched simulation (siBatch)](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/programming/simulation.rst)
- Use in training: Keep thousands of CPU envs as a state matrix; workers load/store rows and the policy input stays a contiguous array.
- Pitfalls: sleep/IPC models need persistent batch (mjData per sim)

```
By default, a batch keeps one mjData per thread, which each thread reuses for the
simulations it runs, so memory scales with threads rather than simulations.
Results are bit-identical to a serial loop over one mjData per simulation, at any thread count.
```

