# Velocity Verlet (average acceleration) integration + quaternion renormalization (`velocity-verlet-quaternion-renorm`)

- Category: `integrator-solver`
- Bottleneck: `numerical-drift`
- Repositories: 1

## Cases

### [microsoft/AirSim](../../analyses/microsoft__AirSim.md)

- Evidence: [AirLib/include/physics/FastPhysicsEngine.hpp · getNextKinematicsNoCollision / computeNextPose](https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/AirLib/include/physics/FastPhysicsEngine.hpp)
- Use in training: A basic form that gets second-order accuracy and attitude-drift suppression together in low-cost rigid-body integration.
- Pitfalls: Uses float (real_T)

```
next.twist.linear = current.twist.linear + (current.accelerations.linear + next.accelerations.linear) * (0.5f * dt_real);
//re-normalize quaternion to avoid accumulating error
```

