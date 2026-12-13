# spencerfolk/rotorpy

## Overview
A multirotor simulator with aerodynamic effects (rotor drag, flapping moment, H-force, induced lift). The sequential version `Multirotor` (numpy + `scipy.integrate.solve_ivp`) and the batched version `BatchedMultirotor` (PyTorch + `torchdiffeq.odeint`) coexist with the same API. The RL-oriented `QuadrotorEnv` inherits SB3 `VecEnv` and runs the batched version with RK4.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| >1000 vehicles 25x over sequential on CPU alone | README.md | No absolute value, same trajectory, dopri5 |

## Techniques
1. **Tensorizing along the batch axis** (`rotorpy/vehicles/multirotor.py::BatchedMultirotor._s_dot_fn`). Rotation matrices (roma), rotor thrust and drag, and `einsum('bijk,bik->bj')` moments as (N,…) tensors. Bottleneck: the Python loop. Pitfall: code duplicated with the sequential version.
2. **Integrate only the remaining drones** (`rotorpy/simulate.py::simulate_batch`): only the subset is `step` with `running_idxs = np.nonzero(~done)`. Records of finished drones are NaN. Pitfall: fancy indexing + numpy decisions synchronize the host every step.
3. **Fixed-step RK4**: the training environment uses `integrator="rk4"`, and the benchmark comment also says "rk4 for fixed step size (faster)". The default is dopri5.
4. **Static collision geometry resident on the device** (`world_collision_tensors`): block geometry is tensorized once and collision checks every step run on the device.
5. **Process-pool data collection** (`examples/parallel_data_collection.py`): `multiprocessing.Pool(min(cpu,40))`, `torch.set_num_threads(1)`.

Use in training: for RL environments, fixed dt, batched tensors, and device-resident static data. However, the anti-patterns below must be avoided to get a GPU gain.

## Verification and measurement
- `tests/test_batched_sims.py::test_batched_operators`: element-wise comparison of the batched versus sequential version (7 control abstractions, tolerance 5e-2).
- `examples/benchmark_batched_simulation.py`: batch-size sweep 2~20000, FPS = sum of terminated steps / wall clock, ru_maxrss.

## Anti-patterns
- The whole batched version `.double()`: a GPU FP64 penalty (estimated).
- A numpy↔torch round trip every step, and Python for loops per environment for info and reset.
- Re-evaluating `statedot` for the IMU (one extra dynamics evaluation per step).
- No `cuda.synchronize` in GPU measurements.
- The sequential version calls the `solve_ivp` adaptive solver once per step.

## Sources
- https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/vehicles/multirotor.py
- https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/simulate.py
- https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/learning/quadrotor_environments.py
- https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/examples/benchmark_batched_simulation.py
- https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/tests/test_batched_sims.py
