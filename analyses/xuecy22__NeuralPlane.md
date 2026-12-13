# xuecy22/NeuralPlane analysis

- Commit 29e67605c5338d5170a3a927c47d18c125a02590 / 77 stars / GPL-3.0 / relevance: core

## Overview
A NeurIPS 2024 fixed-wing RL benchmark. It approximates the aerodynamic tables of the NASA hifi F-16 (Stevens-Lewis lineage) with MLPs and integrates a batch of aircraft with PyTorch eager tensors (torchdiffeq, dt 0.02 s). Environments: Control/Planning/SingleCombat/MultiCombat.

## Speed claims
| Source | Equipment | Precision | Scope | Conversion |
|---|---|---|---|---|
| 10^6 aircraft one step 0.2 s | not stated | fp32 | env.step | 5 M aircraft-steps/s → 0.1 M aircraft-seconds/s |

## Techniques
1. **Table → MLP surrogate** (`hifi_F16_AeroData.py`): an MLP (.pth) each for Cx, Cz, Cm, Cy, Cn, Cl, Cxq and so on.
2. **Tensor batch integration** (`F16_model.py` `update`, `F16_dynamics.py` `nlplant`).
3. **First-order actuator filter** (fixed 0.9/0.1).

## Anti-patterns
- `measure_env.py`: time.time() without synchronize, a print in the JSBSim loop.
- `torch.tensor([0., dt], device=...)` created every step, a chain of hstacks, `odeint_adjoint` in the rollout.
- The filter coefficient is independent of dt.
- Validation is only R²: no trajectory comparison.

## Use in training
Turning tables into MLPs is GPU-friendly, but a trajectory comparison (reference-parity) is essential. Measure with synchronize + warmup. Build constant tensors on the device in advance.

## Sources
- https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/README.md
- https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/measure_env.py
- https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/models/F16_model.py
- https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/models/F16/hifi_F16_AeroData.py
- https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/models/F16/model/test_model.py
