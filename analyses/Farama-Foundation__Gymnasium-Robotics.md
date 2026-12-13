# Farama-Foundation/Gymnasium-Robotics analysis

## Overview
Collection of MuJoCo robot RL environments (Fetch, Shadow Hand, Adroit, Franka Kitchen, Point/Ant Maze, MaMuJoCo). commit 600a0b4. Environments are single CPU instances; parallelization is the job of Gymnasium VectorEnv.

## Speed claims
None.

## Techniques
1. **Externalized reward (GoalEnv)**: `gymnasium_robotics/core.py` `compute_reward(achieved, desired, info)` contract: must equal the step reward. Fetch also handles batched input via `np.linalg.norm(..., axis=-1)` → HER relabeling in batches.
2. **Substeps inside the engine**: `envs/robot_env.py` `mj_step(model, data, nstep=n_substeps)`.
3. **Snapshot reset**: `_reset_sim`: `mj_resetData` + copy of initial qpos/qvel + `mj_forward`.

## Anti-patterns
Old mujoco_py environments coexist.

## Sources
- https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/core.py
- https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/envs/fetch/fetch_env.py
- https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/envs/robot_env.py
