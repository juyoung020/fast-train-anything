# google-deepmind/dm_control

## Overview
A control suite on MuJoCo, Composer (entity-assembly tasks), an MJCF editor, and named indexing (`physics.named.data.qpos['hinge']`). Single CPU environment. There is no speedup path (GPU, batching), but there are devices to reduce Python overhead.

## Speed claims
None.

## Techniques
1. **One C call per substep** (`mujoco/engine.py::Physics.step`): `mj_step(model, data, nstep)`. legacy_step synchronizes observations with `mj_step2 → mj_step(n-1) → mj_step1`.
2. **Skipping empty hooks** (`composer/environment.py::_callable_is_trivial`): not registered if the bytecode is the same as an empty function.
3. **Skipping recompilation** (`recompile_mjcf_every_episode=False`): if the model is unchanged, MJCF compilation is skipped at reset.
4. **Per-observation update period and delay** (`composer/observation/updater.py`).
5. **Divergence guard** (`check_invalid_state`, `PhysicsError`).

## Verification and measurement
Suite tests (determinism and spec), render golden frames (`mujoco/testing/generate_frames.py`).

## Anti-patterns
Composer has Python hooks at every substep → loses the benefit of item 1.

## Sources
- https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/mujoco/engine.py
- https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/rl/control.py
- https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/composer/environment.py
- https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/composer/observation/updater.py
