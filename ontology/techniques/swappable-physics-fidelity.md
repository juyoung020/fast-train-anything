# Swap physics backends (fast_physics, JSBSim, MATLAB, nonphysics, Unreal) in the same scene by config (`swappable-physics-fidelity`)

- Category: `model-reduction`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Swap physics backends (fast_physics·JSBSim·MATLAB·nonphysics·Unreal) by config in the same scene

## Cases

### [iamaisim/ProjectAirSim](../../analyses/iamaisim__ProjectAirSim.md)

- Evidence: [physics/include/base_physics.hpp · BasePhysicsModel](https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/physics/include/base_physics.hpp), [physics/src/fast_physics.cpp · FastPhysicsModel::StepPhysicsBody](https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/physics/src/fast_physics.cpp), [client/python/example_user_scripts/sim_config/robot_quadrotor_nonphysics.jsonc · (nonphysics config)](https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/client/python/example_user_scripts/sim_config/robot_quadrotor_nonphysics.jsonc)
- Use in training: Early training on lightweight physics/nonphysics, fine-tuning on high-fidelity backend (fidelity curriculum)
- Pitfalls: fast_physics uses FP32 trapezoidal integration + collisions corrected by penetration depth (simple response)

```
kin_no_collision.twist.linear = cur_kin.twist.linear +
    (cur_kin.accels.linear + kin_no_collision.accels.linear) * 0.5f * dt_sec;
```

