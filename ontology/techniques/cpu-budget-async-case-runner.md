# Run cases concurrently within a CPU budget via an asyncio Condition (`cpu-budget-async-case-runner`)

- Category: `scheduling-batching`
- Bottleneck: `load-imbalance`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Run cases concurrently within a CPU budget using an asyncio Condition

## Cases

### [gerlero/foamlib](../../analyses/gerlero__foamlib.md)

- Evidence: [src/foamlib/_cases/async_.py · AsyncFoamCase.max_cpus, _cpus_cond, _cpus, run_all](https://github.com/gerlero/foamlib/blob/7d082beaead1883a0be73e83a19f2b388add3d03/src/foamlib/_cases/async_.py)
- Use in training: In sim-based HPO and design sweeps, reserve the cores each case needs to fill the machine without oversubscription.
- Pitfalls: Parallel-decomposed (decomposePar) cases reserve multiple CPUs — wait so reservations do not exceed max_cpus

