# learnsyslab/crazyflow

- Commit `e9d5f322`, Python/JAX, MIT, 218 stars. A batched, differentiable quadrotor simulation.
- relevance: core.

## Speed claims
| n_worlds | CPU(7950X) | GPU(RTX 4090) |
|---|---|---|
| 64 | 3.3 M | 1.2 M |
| 1 024 | 9.2 M | 18.7 M |
| 16 384 | 11.9 M | 257 M |
| 65 536 | 15.6 M | 678 M |
| 262 144 | 12.6 M | 914 M |
- One step = 500 Hz Euler physics + attitude control + first-order rotor, fp32. 914M/500 = 1.83M aircraft-seconds/s.
- Caution: `block_until_ready` at every iteration (including dispatch latency).

## Techniques
### 1. jit + scan (`jit-whole-step`, `substeps-in-kernel`)
```python
pipeline = tuple(self.step_pipeline.values())
@partial(jax.jit, static_argnames="n_steps")
def step(data, n_steps=1):
    data, _ = jax.lax.scan(single_step, data, length=n_steps, unroll=1)
```
### 2. Branch removal (`compile-time-branching`, `mask-instead-of-branch`)
- Pipeline tuple snapshot, `jnp.where` of `pytree_replace`, `controllable` control-period mask.
### 3. Reset pipeline jit (`ic-pool-masked-reset`)
- `DroneEnv`: the randomization function goes in `reset_pipeline` with NEXT_STEP auto-reset, `_marked_for_reset` device arrays.
### 4. Lazy synchronization (`lazy-auxiliary-compute`), sharding (`world-axis-sharding`), precision (`fp32-default`)
### 5. Identified dynamics (`system-id-from-flight-logs`)

## Verification and measurement
- Firmware Mellinger comparison with hypothesis fuzzing, gradient tests.
- `benchmark/main.py::analyze_timings`: a JIT-contamination warning if max/min > 10.

## Anti-patterns
- On small batches the GPU is slower than the CPU (64 worlds), with measurements synchronized every iteration.

## Sources
- https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/sim.py
- https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/utils.py
- https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/envs/drone_env.py
- https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/sharding.py
- https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/benchmark/main.py
- https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/tests/fuzzing/test_mellinger.py
