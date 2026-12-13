# google-deepmind/mujoco_playground — MuJoCo team robot environment collection

## Overview
The current version is MuJoCo Warp + PyTorch (reaf_sim's TaskLayer/DeviceLayer). Includes SO-101 teleoperation and sim2real examples. Old JAX/MJX environments moved to rss2025.

## Speed claims
No numbers in the repository.

## Techniques
1. **Framework overhead %** (`_src/benchmark.py::testspeed`): physics-only `sim.step(decimation)` SPS and `env.step` SPS are each wrapped with `wp.synchronize()` and measured, giving `100*(1-env/physics)`.
2. **Persistent contiguous output buffer**: measurements are committed to a fixed-address buffer, and a partial reset updates only the reset envs. Substep measurements are zero-copy views (no in-place modification by handlers).
3. **Substep command/measurement handlers**: delay, noise and dropout as batch tensors.

## Use in training
Before optimizing, measure overhead% first to decide whether to fix the physics or the wrapper. Fixed observation-buffer addresses go well with CUDA graphs.

## Sources
- https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/mujoco_playground/_src/benchmark.py
- https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/docs/user_guide/device_layer.rst
