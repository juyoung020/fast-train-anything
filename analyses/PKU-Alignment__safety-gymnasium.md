# PKU-Alignment/safety-gymnasium

## Overview
Safe RL benchmark (cost signal). MuJoCo CPU tasks (Goal/Button/Push/Circle, velocity tasks, multi-agent) and Isaac Gym GPU tasks (ShadowHand Safe, Franka).

## Speed claims
None.

## Techniques
1. **Shared-memory asynchronous vector environment** (`safety_gymnasium/vector/async_vector_env.py`): observations go through `write_to_shared_memory`, and only (reward, cost, termination, info) go through the pipe.
2. **jit fusion of GPU-task reward and cost** (`ShadowHandOver_Safe_joint.py::compute_hand_reward`, `compute_cost`): `@torch.jit.script`, `torch.where`.
3. **frameskip substeps** (`bases/underlying.py::simulation_forward`): `mj_step` × binomial(10, p=1.0) → `mj_forward` once.
4. **Pseudo-lidar** (`bases/base_task.py::_obs_lidar_pseudo`): instead of ray casting, an analytic "closeness" value goes into angle bins. Natural lidar (`mj_ray` per-bin loop) is optional.

## Verification and measurement
pytest smoke level. No benchmarks.

## Anti-patterns
- Natural lidar: `mj_ray` in Python for each bin.
- `reset_buf.nonzero()` synchronization in the Isaac task.

## Sources
- https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/bases/underlying.py
- https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/bases/base_task.py
- https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/vector/async_vector_env.py
- https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py
