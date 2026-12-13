# learnsyslab/gym-pybullet-drones

## Overview
A PyBullet quadrotor RL environment (single and multi, PettingZoo wrapper, vision observations). CPU Python loop structure. relevance: partial: mostly an anti-pattern.

## Speed claims (paper branch README, seed notes)
| Condition | Speed-up | Conversion |
|---|---|---|
| 240 Hz, 1 drone, no vision | 15.5x | about 3,700 physics steps/s |
| 240 Hz, 80 drones | 0.8x | about 15,000 drone-steps/s |
| 1000 Hz (safe-control-gym README) | 21.5x | about 21,500 physics steps/s |

## Techniques
1. **Substep loop**: `envs/BaseAviary.py` `step`: a Python double loop of `PYB_STEPS_PER_CTRL` x `NUM_DRONES` and then `p.stepSimulation`.
2. **Optional extra computation**: vision capture period, Physics enum (PYB/DYN/GND/DRAG/DW).

## Anti-patterns
- The per-entity loop is Python → tens of thousands of times different from the GPU batch type (crazyflow 914M steps/s).
- Training example `n_envs=1`.

## Sources
- https://github.com/learnsyslab/gym-pybullet-drones/blob/ec356345fbd9fa43b5495b457dd0f5dd13bcdccb/gym_pybullet_drones/envs/BaseAviary.py
- https://github.com/learnsyslab/gym-pybullet-drones/blob/ec356345fbd9fa43b5495b457dd0f5dd13bcdccb/gym_pybullet_drones/examples/learn.py
