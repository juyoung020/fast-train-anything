# TensorAeroSpace/TensorAeroSpace

## Overview
A framework wrapping F-16 (longitudinal/lateral nonlinear, damage models), B747/B737, satellite, rocket and quadrotor models as Gymnasium environments and collecting controllers such as PPO, SAC, DSAC, IHDP, ET-DHP and MPC. From the training-speedup view, the torch batched environment of the B747 linear model and asynchronous checkpoint saving are the material; the rest are scalar NumPy loops and so are anti-pattern examples. relevance: partial.

## Speed claims
None.

## Techniques
### 1. Torch batched linear environment (torch-batched-linear-env, new)
- `tensoraerospace/envs/b747_vec_torch.py` `ImprovedB747VecEnvTorch.step`
- Continuous (A,B) are discretized once with `scipy.signal.cont2discrete` → float32 torch tensors resident on the device → N simultaneous steps with `x @ Ad.T + u @ Bd.T`. Rate and magnitude limits are also batched with clamp, and all reward terms (error, rate of change, jerk, progress shaping) are tensor operations.
- Pitfall: host synchronization from `torch.where(done)` and `mask.sum().item()` on the reset path.

### 2. Partial reset (ic-pool-masked-reset)
- `_reset_done(done)`: only finished indices have state, counters and reference signals reset.

### 3. Asynchronous best checkpoint (async-checkpoint-writer, new)
- `agent/ppo/model.py` `_AsyncBestCheckpointSaver`: maxsize=1 queue + daemon thread. When a new job arrives the pending job is discarded. `_atomic_torch_save` is tmp→os.replace. Save failures are only warnings (training is not interrupted).

### 4. Simulink code-generated DLL (codegen-from-model)
- `aerospacemodel/simulinkModel/*/..._ert_shrlib_rtw/*.c` and the win64 DLL are committed. Called via Python rtwtypes.

### 5. One-time load of aerodynamic tables (table-interp-search)
- `f16/nonlinear/angular/aero.py`: the npz table is fixed as a RegularGridInterpolator at import. But each query builds an array per scalar.

## Verification and measurement
- CI quality gates: flake8≤30, ruff=0, mypy=0, bandit high=0 (`.github/ci-baselines.json`).

## Anti-patterns
- Scalar interpolation queries of nonlinear models and single-instance NumPy environments are unsuitable for bulk RL sampling.

## Sources
- https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/envs/b747_vec_torch.py
- https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/agent/ppo/model.py
- https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/aerospacemodel/f16/nonlinear/angular/aero.py
- https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/aerospacemodel/b747/nonlinear/_integrators.py
