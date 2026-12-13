# Auxiliary work (collision, failure) only when needed (`lazy-auxiliary-compute`)

- Category: `kernel-structure`
- Bottleneck: `algorithmic-complexity`, `launch-overhead`, `memory-roundtrip`, `python-overhead`, `wallclock-eval-cost`
- Repositories: 12

Also known as: Allocate the preconditioner diagonal vector only inside the second-order branch (first-order path costs zero) / Camera rendering and RTF display only at their rate and in render mode / Compute auxiliary outputs such as energy, angular momentum and the gravity vector only on request via an nargout check / Compute cache entries only when needed at Eval time / Compute collision response only when collision info exists / Compute collision response only when there is a collision, with a resting-state (grounded hold) check / Disable ideal-point computation when not needed / Fault-injection stage re-captures its segment only on the first fault / Identify quadratic terms only when needed (nonlinear by default), compressed representation of linear sums with quicksum(linear=True) / Skip gradient computation in the screening stage (with_grad=False) / Sync MJX collision/render only in methods that need it (requires_mujoco_sync) / Vision capture only at its own rate (IMG_CAPTURE_FREQ); ground effect, drag, downwash are optional modes

## Cases

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- Evidence: [include/cppoptlib/solver/lbfgs.h · preconditioner_diagonal (if constexpr)](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- Effect: claim: ~5% saved on small problems; source: include/cppoptlib/solver/lbfgs.h; conditions: first-order problems
- Use in training: Create buffers for optional features only when the feature is on.

```
// For first-order problems ... allocating
// a fresh dynamic-sized vector every outer iteration costs ~5 percent
// of total run time at small problem sizes.  We hoist the allocation
// into the second-order branch
```

### [Pyomo/pyomo](../../analyses/Pyomo__pyomo.md)

- Evidence: [doc/OnlineDocs/explanation/philosophy/expressions/performance.rst · quicksum / lazy identification of quadratic terms](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/doc/OnlineDocs/explanation/philosophy/expressions/performance.rst)
- Use in training: Defer structure analysis until needed, and have the caller give hints when the structure is known
- Pitfalls: quicksum can be slower than built-in sum, but later standard-form generation gets faster (docs)

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- Evidence: [systems/framework/cache.h · CacheEntryValue (reuse if "up to date")](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/systems/framework/cache.h)
- Use in training: Unused output ports are never computed.

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- Evidence: [ARCHITECTURE.md · sim.inject(path, mode) — The stage joins the graph at the signal's first fault](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/ARCHITECTURE.md)
- Use in training: Keep rarely used extra computation out of the default graph for zero steady-state cost

### [iamaisim/ProjectAirSim](../../analyses/iamaisim__ProjectAirSim.md)

- Evidence: [physics/src/fast_physics.cpp · FastPhysicsModel::StepPhysicsBody (Step 3 - with collision response if needed)](https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/physics/src/fast_physics.cpp)
- Use in training: Skip the collision path on contact-free steps

### [jjshoots/PyFlyt](../../analyses/jjshoots__PyFlyt.md)

- Evidence: [PyFlyt/core/drones/quadx.py · QuadX.update_last (use_camera and physics_step % physics_camera_ratio == 0)](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/drones/quadx.py), [PyFlyt/core/aviary.py · Aviary.step (if self.render; "print RTF every 0.5 seconds, this actually adds considerable overhead")](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/aviary.py)
- Use in training: During training fully disable rendering and debug-output paths, and compute only the sensors needed for observations at their rate

```
if self.use_camera and (physics_step % self.physics_camera_ratio == 0):
```

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- Evidence: [src/MultiObjectiveAlgorithms.jl · ComputeIdealPoint](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/MultiObjectiveAlgorithms.jl)
- Effect: claim: Saves as many single-objective solves as there are objectives; source: README.md; conditions: when the ideal point is not needed
- Use in training: Provide default-off options for auxiliary reporting metrics.

```
Computing the ideal point requires as many solves as the dimension of the
objective function. Thus, if you do not need the ideal point information, you
can improve the performance of MOA by setting the `MOA.ComputeIdealPoint()`
```

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- Evidence: [crazyflow/sim/sim.py · requires_mujoco_sync (mjx_synced flag)](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/sim.py)
- Use in training: Compute expensive auxiliary state (collision, render) only when needed via a dirty flag.
- Pitfalls: MJX collision is detection-only, not fed into dynamics (seed notes)

### [learnsyslab/gym-pybullet-drones](../../analyses/learnsyslab__gym-pybullet-drones.md)

- Evidence: [gym_pybullet_drones/envs/BaseAviary.py · BaseAviary.__init__ (VISION_ATTR, IMG_CAPTURE_FREQ) / Physics enum](https://github.com/learnsyslab/gym-pybullet-drones/blob/ec356345fbd9fa43b5495b457dd0f5dd13bcdccb/gym_pybullet_drones/envs/BaseAviary.py)
- Use in training: Enable expensive rendering and auxiliary physics only at the rates/modes that need them.
- Pitfalls: Error if IMG_CAPTURE_FREQ is not a multiple of PYB_STEPS_PER_CTRL

### [microsoft/AirSim](../../analyses/microsoft__AirSim.md)

- Evidence: [AirLib/include/physics/FastPhysicsEngine.hpp · updatePhysics / getNextKinematicsOnCollision (enable_ground_lock_)](https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/AirLib/include/physics/FastPhysicsEngine.hpp)
- Use in training: Make auxiliary computation unneeded in most steps conditional.

### [shahilrozmi/c172s-flight-dynamics-autopilot-lab](../../analyses/shahilrozmi__c172s-flight-dynamics-autopilot-lab.md)

- Evidence: [c172sRigidBody6DofEom.m · c172sRigidBody6DofEom](https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/c172sRigidBody6DofEom.m)
- Use in training: In integrator inner stages (k2-k4) and rollout hot paths, request only derivatives to skip auxiliary physical-quantity computation.

```
if nargout > 1
    aux.bodyToNED = bodyToNED;
    aux.translationalKineticEnergy_J = 0.5*model.mass_kg*(velocityBody_mps.'*velocityBody_mps);
end
```

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- Evidence: [src/pysurrogate/dace/fit.py · batch_obj_grad(with_grad)](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py)
- Use in training: Turn off the autograd graph and gradient computation in evaluation-only rollouts (no_grad).

```
with_grad: Whether to compute the theta-gradient. ``False`` skips the gradient
    work entirely (the dominant cost: forming ``Rinv``, the per-theta kernel
    derivatives, and the trace terms)
```

