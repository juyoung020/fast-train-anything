# Turn MuJoCo warnings (divergence) into exceptions and retry on reset failure (`physics-divergence-guard`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

## Cases

### [google-deepmind/dm_control](../../analyses/google-deepmind__dm_control.md)

- Evidence: [dm_control/mujoco/engine.py · Physics.check_invalid_state / suppress_physics_errors](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/mujoco/engine.py), [dm_control/rl/control.py · PhysicsError](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/rl/control.py)
- Use in training: After speedups (large dt, FP32), surface divergence via exceptions/counters rather than passing silently

