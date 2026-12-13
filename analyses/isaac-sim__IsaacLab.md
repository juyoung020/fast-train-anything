# isaac-sim/IsaacLab — GPU-parallel robot learning framework

## Overview
On DirectRLEnv/ManagerBasedRLEnv, an env step = action processing → decimation substeps (physics) → reward, termination and reset → observation. Physics backends are swappable: PhysX, Newton (MJWarp/Kamino) and ovphysx.

## Speed claims (environment-performance.csv, RTX PRO 6000 Blackwell, 4096 env)
| Task | Backend | runtime FPS | training (rsl_rl) FPS |
|---|---|---|---|
| Isaac-Ant | newton_mjwarp | 843,441 | 548,561 |
| Isaac-Ant | ovphysx | 632,438 | 388,631 |
| Isaac-Ant | isaacsim_physx | 487,565 | 304,266 |
| Isaac-Ant | newton_kamino | 123,800 | 111,771 |

## Techniques
1. **substeps-in-kernel**: if the backend handles decimation, it is done at once (`_physics_handles_decimation`) ([direct_rl_env.py](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/envs/direct_rl_env.py)).
2. **no-host-sync**: the docstring states that `reset_buf.nonzero()` causes CUDA synchronization, and the mask-based reset override returns None to bypass it.
3. **mask-instead-of-branch**: the first-push fill of the circular buffer is done with `torch.where(out=)` ([circular_buffer.py](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/utils/buffers/circular_buffer.py)).
4. **size-adaptive-shift-strategy**: small frames use 2-kernel cat (launch latency dominates), large frames use per-slot copies (bandwidth dominates).
5. **preallocated-out-reductions**: reward terms written with out=, `sum(out=)`, `add_(alpha=dt)`, zero-weight terms skipped ([reward_manager.py](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/managers/reward_manager.py)).
6. **bench-record-provenance**: FPS mean, standard deviation and maximum, VRAM, GPU utilization, driver and git commit in a CSV.

## Use in training
- The choice of physics backend is the biggest lever (7x difference on the same task).
- Find nonzero, boolean indexing, any() and .item() in the step path and replace them with masks.

## Anti-patterns
- If render_interval < decimation, rendering repeats.

## Sources
- https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/envs/direct_rl_env.py
- https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/utils/buffers/circular_buffer.py
- https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/managers/reward_manager.py
- https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/docs/source/_static/benchmarks/environment-performance.csv
