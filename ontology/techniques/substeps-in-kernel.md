# Substep loop inside the kernel/scan, state resident in registers (`substeps-in-kernel`)

- Category: `kernel-structure`
- Bottleneck: `iteration-count`, `launch-overhead`, `memory-roundtrip`, `numerical-drift`, `python-overhead`
- Repositories: 15

Also known as: Delegate decimation substeps to the physics backend when it can handle them in one call / Iterate path-dependent (viscoelastic) load steps inside the loss function with lax.scan or fori_loop / Loop n_sub frames inside the kernel with state in registers, write once at the end / PYB_STEPS_PER_CTRL physics steps per control tick (Python loop) / Put the RK4 time loop inside lax.scan/fori_loop and jit once / Repeat several PyBullet steps per control step (PYB_STEPS_PER_CTRL) / Run n physics substeps of one control step as a single C call mj_step(model, data, nstep) / Run sub-physics steps with lax.scan for agent_interaction_steps / Run substeps inside the C loop via mj_step(nstep=n_substeps) / Several steps inside lax.scan / Sub-sim steps of one action inside lax.scan / Substep loop (velocity integration -> warm start -> biased solve -> position integration -> relaxation) / Substeps via lax.scan (tunable unroll) / Unroll physics substeps inside the ring (substeps x clear→actuator→step) within the same graph / action_repeat as lax.scan inside EpisodeWrapper

## Cases

### [Farama-Foundation/Gymnasium-Robotics](../../analyses/Farama-Foundation__Gymnasium-Robotics.md)

- Evidence: [gymnasium_robotics/envs/robot_env.py · MujocoRobotEnv._mujoco_step — mj_step(self.model, self.data, nstep=self.n_substeps)](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/envs/robot_env.py)
- Use in training: n physics steps per control step as an engine-internal loop instead of a Python loop

### [ImperialCollegeLondon/FENIAX](../../analyses/ImperialCollegeLondon__FENIAX.md)

- Evidence: [feniax/systems/sollibs/runge_kutta.py · rk4 (@partial(jax.jit, static_argnames=['N','f']), jax.lax.scan)](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/systems/sollibs/runge_kutta.py), [feniax/systems/sollibs/runge_kutta.py · rk4fori](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/systems/sollibs/runge_kutta.py)
- Use in training: Put fixed-dt integration loops in scan so there are no per-step Python round trips.
- Pitfalls: N and f are static, so changing the step count recompiles

```
@partial(jax.jit, static_argnames=['N', 'f'])
def rk4(ys0, dt, N, f, args):
    ...
    last_carry, yt = jax.lax.scan(step, (0, ys0), None, length = N - 1)
```

### [avianphysics/avian](../../analyses/avianphysics__avian.md)

- Evidence: [src/dynamics/solver/plugin.rs · SolverPlugin docs - Substepping loop (SubstepSchedule x SubstepCount)](https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/plugin.rs)
- Use in training: Stabilize stiff contacts with substep count rather than iteration count (TGS-soft family)

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- Evidence: [nexus_uav/_src/core/stages.py · build_ring (for _ in range(substeps))](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/nexus_uav/_src/core/stages.py)
- Use in training: When control period > physics period, put substeps in one graph so each policy call costs one host round trip
- Pitfalls: Control input is zero-order-hold during substeps

### [dynamicslab/hydrogym](../../analyses/dynamicslab__hydrogym.md)

- Evidence: [hydrogym/jax/envs/channel_fd.py · jax.lax.scan(body, st0, None, length=self.nsteps)](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/envs/channel_fd.py), [hydrogym/jax/solvers/channel_fd.py · ChannelFD.run](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/solvers/channel_fd.py)
- Use in training: Bundle fluid steps between control ticks in scan for a single jit

### [google-deepmind/dm_control](../../analyses/google-deepmind__dm_control.md)

- Evidence: [dm_control/mujoco/engine.py · Physics.step / _step_with_up_to_date_position_velocity](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/mujoco/engine.py), [dm_control/rl/control.py · Environment.step (self._physics.step(self._n_sub_steps))](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/rl/control.py)
- Use in training: If there is no Python intervention between substeps, pass nstep to the C loop for one boundary crossing
- Pitfalls: legacy_step=True adds an extra mj_step1 call for observation sync (assumes Euler; comment notes RK4 needs extra mj_step1)
- Pitfalls: Composer calls Python hooks (before_substep/after_substep) every substep, losing this gain

```
mujoco.mj_step2(self.model.ptr, self.data.ptr)
if nstep > 1:
    mujoco.mj_step(self.model.ptr, self.data.ptr, nstep-1)
mujoco.mj_step1(self.model.ptr, self.data.ptr)
```

### [google/brax](../../analyses/google__brax.md)

- Evidence: [brax/envs/wrappers/training.py · EpisodeWrapper.step (jax.lax.scan(f, state, (), self.action_repeat))](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/envs/wrappers/training.py)
- Use in training: Several physics steps per policy step in one graph via scan

```
state, rewards = jax.lax.scan(f, state, (), self.action_repeat)
```

### [isaac-sim/IsaacLab](../../analyses/isaac-sim__IsaacLab.md)

- Evidence: [source/isaaclab/isaaclab/envs/direct_rl_env.py · DirectRLEnv.step (steps_per_call = decimation if _physics_handles_decimation)](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/envs/direct_rl_env.py)
- Use in training: Decouple policy rate from physics rate and move the substep loop out of Python (into the backend)
- Pitfalls: If render_interval < decimation, multiple renders per env step — prints a warning

```
steps_per_call = self.cfg.decimation if self._physics_handles_decimation else 1
for _ in range(self.cfg.decimation // steps_per_call):
    self._apply_action(); self.scene.write_data_to_sim(); self.sim.step(render=False)
```

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- Evidence: [jsbsim_f16_cuda/fused_core.py · stick_step (#pragma unroll 1 / for k < n_sub / core_store)](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py)
- Effect: claim: 87-227x versus torch+CUDA graph; source: docs/benchmarks.md; conditions: RTX 5070 Ti, fp32, 1,024-262,144 aircraft
- Use in training: If one control period spans several physics frames, run the substeps as an in-kernel loop to eliminate state round trips.
- Pitfalls: CUDA graphs only remove launches, not global-memory round trips of intermediates; graphs add almost nothing to a single fused kernel

```
#pragma unroll 1
for (int k = 0; k < n_sub; ++k) {
    Pre s; core_pre(c, s, E);
    core_post(c, s, E, h0, h1, h2, h3, snap, dbg ? ... : 0);
}
core_store(c, P, i, N);
```

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- Evidence: [crazyflow/sim/sim.py · build_step_fn (jax.lax.scan(single_step, data, length=n_steps, unroll=1))](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/sim.py)
- Use in training: Run several physics steps per control tick inside scan to remove host round trips.
- Pitfalls: Comment - larger unroll gives XLA more fusion freedom at the cost of longer compile time

```
pipeline = tuple(self.step_pipeline.values())
def single_step(data, _):
    for fn in pipeline:
        data = fn(data)
    return data, None
@partial(jax.jit, static_argnames="n_steps")
def step(data, n_steps=1):
    data, _ = jax.lax.scan(single_step, data, length=n_steps, unroll=1)
```

### [learnsyslab/gym-pybullet-drones](../../analyses/learnsyslab__gym-pybullet-drones.md)

- Evidence: [gym_pybullet_drones/envs/BaseAviary.py · BaseAviary.step](https://github.com/learnsyslab/gym-pybullet-drones/blob/ec356345fbd9fa43b5495b457dd0f5dd13bcdccb/gym_pybullet_drones/envs/BaseAviary.py)
- Use in training: Keep the split control/physics rate structure, but replace per-entity loops with batched ops or GPU kernels.
- Pitfalls: PYB_FREQ must be a multiple of CTRL_FREQ (checked in constructor)
- Pitfalls: Drone count x substeps x physics-mode branches all in Python - below real time at 80 drones

```
for _ in range(self.PYB_STEPS_PER_CTRL):
    for i in range (self.NUM_DRONES):
        if self.PHYSICS == Physics.PYB:
            self._physics(clipped_action[i, :], i)
    ...
    if self.PHYSICS != Physics.DYN:
        p.stepSimulation(physicsClientId=self.CLIENT)
```

### [learnsyslab/safe-control-gym](../../analyses/learnsyslab__safe-control-gym.md)

- Evidence: [safe_control_gym/envs/gym_pybullet_drones/base_aviary.py · BaseAviary._advance_simulation](https://github.com/learnsyslab/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/safe_control_gym/envs/gym_pybullet_drones/base_aviary.py)
- Use in training: Separate control and physics rates, but for speed move substeps into compiled code.
- Pitfalls: Substep loop is Python with per-step branches, unlike substep fusion inside a GPU kernel

```
for _ in range(self.PYB_STEPS_PER_CTRL):
    ...
    if self.PHYSICS != Physics.DYN:
        p.stepSimulation(physicsClientId=self.PYB_CLIENT)
```

### [sandialabs/pancax](../../analyses/sandialabs__pancax.md)

- Evidence: [pancax/loss_functions/base_loss_function.py · PhysicsLossFunction.path_dependent_loop (use_fori_loop -> jax.lax.fori_loop, otherwise jax.lax.scan)](https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/loss_functions/base_loss_function.py), [pancax/loss_functions/weak_form_loss_functions.py · EnergyLoss.path_dependent_call](https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/loss_functions/weak_form_loss_functions.py)
- Use in training: Keep time-step state passing inside the kernel with scan.
- Pitfalls: fori_loop requires a static length for backprop - an option for comparing the two approaches (comment "for testing other looping")

### [tayalmanan28/MuJoCo-Tutorial](../../analyses/tayalmanan28__MuJoCo-Tutorial.md)

- Evidence: [examples/mjx_parallel.py · simulate_batch (jax.lax.scan(step_fn, data, None, length=n_steps))](https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/examples/mjx_parallel.py)
- Use in training: Compile n rollout steps with scan to remove host round trips
- Pitfalls: Notebook 07's throughput measurement repeats batched_step in a Python for loop (no scan) - slower than the scan version (inferred)

### [xuecy22/AeroPlanax](../../analyses/xuecy22__AeroPlanax.md)

- Evidence: [envs/aeroplanax.py · jax.lax.scan(step_sim_fn, init=state, length=self.agent_interaction_steps)](https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/envs/aeroplanax.py)
- Use in training: Separate the policy period from the physics period within one jit.

