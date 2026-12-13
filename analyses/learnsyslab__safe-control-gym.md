# learnsyslab/safe-control-gym

## Overview
A PyBullet-based CartPole and quadrotor safe-control benchmark. Each environment provides a CasADi symbolic prior model so MPC/GP-MPC/safe RL can be compared under the same conditions. CPU only. relevance: partial (the purpose is providing symbolic models rather than throughput).

## Speed claims (README, i7-1068NG7, no GPU)
| Environment | GUI | Control | Physics | Constraints and disturbances | Speed-up | Conversion |
|---|---|---|---|---|---|---|
| cartpole | X | 50 Hz | 1000 Hz | None | 24.73x | about 24,700 physics steps/s |
| quadrotor | X | 50 Hz | 1000 Hz | None | 9.28x | about 9,300 |
| quadrotor | X | 50 Hz | 1000 Hz | Yes | 7.62x | about 7,600 |
| gym-pyb-drones | X | 50 Hz | 1000 Hz | None | 21.50x | about 21,500 |

## Techniques
1. **CasADi symbolic model** (symbolic-prior-model-casadi, new): `math_and_models/symbolic_systems.py`: fc, fd (cs.integrator), df/dx, df/du, and second-derivative functions of the cost.
2. **acados generated solver** (model-codegen-compiled-solver): `controllers/mpc/mpc_acados.py`.
3. **Substep loop** (substeps-in-kernel, Python version): `base_aviary.py` `_advance_simulation`.
4. **SubprocVecEnv** — `env_wrappers/vectorized_env/subproc_vec_env.py`.

## Anti-patterns
- Python loop + CPU physics → an upper limit of tens of thousands of steps/s. Orders of magnitude different from GPU batches (crazyflow, etc.).

## Sources
- https://github.com/learnsyslab/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/README.md
- https://github.com/learnsyslab/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/safe_control_gym/math_and_models/symbolic_systems.py
- https://github.com/learnsyslab/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/safe_control_gym/envs/gym_pybullet_drones/base_aviary.py
- https://github.com/learnsyslab/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/safe_control_gym/controllers/mpc/mpc_acados.py
