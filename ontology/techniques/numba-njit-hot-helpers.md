# Split only small hot formulas (thrust/torque, rotation matrices) into numba njit static functions (`numba-njit-hot-helpers`)

- Category: `jit-compilation`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Split only small hot formulas (thrust/torque, rotation matrix) into numba njit static functions

## Cases

### [jjshoots/PyFlyt](../../analyses/jjshoots__PyFlyt.md)

- Evidence: [PyFlyt/core/utils/compile_helpers.py · jitter](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/utils/compile_helpers.py), [PyFlyt/core/abstractions/motors.py · Motors._jitted_compute_thrust_torque](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/abstractions/motors.py), [PyFlyt/pz_envs/fixedwing_envs/ma_fixedwing_base_env.py · MAFixedwingBaseEnv._jitted_compute_unit_rotation_forward](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/pz_envs/fixedwing_envs/ma_fixedwing_base_env.py)
- Use in training: Minimally invasive way to cut Python overhead in CPU envs by wrapping only pure numpy formulas in njit
- Pitfalls: numba-compatible syntax constraints, e.g. using [..., 0] instead of squeeze
- Pitfalls: Loops outside the function (per-vehicle applyExternalForce calls) remain Python, limiting the gain (estimate)

```
def jitter(func, **kwargs):
    return nb.njit(func, **kwargs)
@staticmethod
@jitter
def _jitted_compute_thrust_torque(rotation, throttle, max_rpm, ...):
```

