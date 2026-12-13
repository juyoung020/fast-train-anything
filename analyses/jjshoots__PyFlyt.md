# jjshoots/PyFlyt

## Overview
A PyBullet (CPU) based UAV RL simulator. Quadrotor, fixed-wing and rocket, with Gymnasium and PettingZoo (including dogfight) environments. The structure is a Python loop per aircraft object (`Aviary.step`).

## Speed claims
No published numbers.

## Techniques
1. **Integer-ratio multirate** (`PyFlyt/core/aviary.py::Aviary.reset`, `quadx.py::update_control`): `updates_per_step = physics_hz / min(control_hz)`, checks that the ratio is an integer. Control and camera only when `physics_step % ratio`. Training: bundle policy 30 Hz / physics 240 Hz into one env.step.
2. **Lazy render and camera computation**: RTF is computed only in render mode (comment: "this actually adds considerable overhead").
3. **numba njit small functions** (`compile_helpers.py::jitter`, `motors.py::_jitted_compute_thrust_torque`): only thrust, torque and rotation matrices are njit'ed. Pitfall: numba syntax restrictions (`[...,0]`), and the outer loop is still Python.
4. **[n,n] engagement-judgment broadcast** (`ma_fixedwing_dogfight_env.py::_compute_combat_state`): separation, angle, offset, cone, range, pursuit → hit all at once. Beware of NaN on the diagonal. Directly applicable to air-combat reward design.

## Verification and measurement
`tests/test_gym_envs.py`, `tests/test_pz_envs.py`: API and smoke-test level. No performance benchmarks.

## Anti-patterns
- 4 per-aircraft list comprehensions per physics step + a Python loop over contact points.
- Individual `applyExternalForce` calls per motor.
- Hot-path assert (`np.all` range check).

## Sources
- https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/aviary.py
- https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/abstractions/motors.py
- https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/utils/compile_helpers.py
- https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/pz_envs/fixedwing_envs/ma_fixedwing_dogfight_env.py
