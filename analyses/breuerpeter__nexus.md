# breuerpeter/nexus

commit `69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e` · Apache-2.0 · Python(Warp/Newton) · relevance: core

## Overview
A flight-stack simulator on Newton (Warp) physics. PX4 SITL lockstep, PID, acados MPC, sampling MPC and learned policies run in the same tick loop. `nexus-rl/` is a quadcopter GoTo PPO task that runs Isaac Lab without Kit on the Newton backend.

## Speed claims
| Source | Condition | Value |
|---|---|---|
| docs/data/examples_bench.json (CI) | A10G, PID example, steady | 6.24× real time |
| docs/design/execution.md | RTX 5080, PID 1 graph | ~19× (reference value) |
| Same document | PX4 lockstep | ~3.7× (previous CPU ~1.0×) |
| Same document | acados / learned policy | 1.4× / 4.8× (CPU 0.7× / 0.5×) |
This is closed-loop RTF, not physics-only throughput. The substep frequency is not confirmed.

## Techniques
### 1. Phase loop + CUDA Graph cut only at host phases (cuda-graph-capture)
`nexus_uav/_src/core/stages.py` `build_ring` builds the loop in the order clock → [clear → command, actuator, force → step]×substeps → state → sensor → estimator → guidance → control → record, and `partition` cuts at host phases so the largest device-phase spans become segments. `loop.py`:
```python
with wp.ScopedCapture() as cap:
    for st in seg.stages: st.run(tick)
graphs.append(cap.graph)
...
replay = wp.capture_launch
```
Log example: `graph(clock -> clear -> esc×4 -> propeller×4 -> step -> state -> imu -> mag -> baro -> gps) host(truth) host(exchange) graph(record)`. Pitfall: allocate all buffers before capture, and recording is also a device phase (no D2H).

### 2. Unrolling substeps (substeps-in-kernel)
With `for _ in range(substeps)` of `build_ring`, substeps go in the same graph.

### 3. Graph-safe random numbers (counter-based-rng, new technique)
`core/seedtree.py` `seed_for` = 32 bits of sha256(seed:name) → `wp.rand_init` + a device tick counter. If the noise does not change on every graph replay, PX4 judges the sensor failed and position fusion does not start (stated in the documentation).

### 4. Capture and AD share the same kernels (shared-kernels-capture-and-ad, new technique)
`execution.md` "Capture and automatic differentiation share one prerequisite": not crossing the host boundary is the common precondition of both. Components take buffers as arguments (capture = persistent double buffers, BPTT = per-step state). `gradient_cosine[gain_tuning]=1.0` is in the bench data.

### 5. Lazy capture for fault injection (lazy-auxiliary-compute)
`ARCHITECTURE.md:70`: only that segment is recaptured at the signal's first fault → zero cost if there is no injection.

## Verification and measurement
- Determinism: CPU single thread = bit-exact reference (compare two runs), GPU = tolerance gate. Due to mujoco-warp float atomics.
- steady RTF: excludes the first 250 control steps, min/avg/max/σ over a 1000-tick window (`loop.py` `_record_rtf`).
- CI gate: `scripts/ci/examples_baselines.json` (A10G fixed, min_frac/max_frac), per-commit `bench/<sha>.json` trend.
- Quality: evo APE, number reached and gradient cosine are in the same record as RTF.

## Anti-patterns
- Do not use total wall-clock as the speed metric (it includes compilation and settling).
- Host RNG noise inside a captured graph = frozen sensor values.
- Real PX4 cannot be reproduced bit for bit because of its multithreaded work queues → replaced by open-loop replay of the actuator stream.

## Sources
- https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/design/execution.md
- https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/stages.py
- https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/loop.py
- https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/seedtree.py
- https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/reference/benchmarking.md
- https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/data/examples_bench.json
