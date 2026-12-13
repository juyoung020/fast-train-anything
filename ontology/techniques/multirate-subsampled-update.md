# Force physics rate to an integer multiple of control and camera rates and skip the remaining steps (`multirate-subsampled-update`)

- Category: `training-loop`
- Bottleneck: `python-overhead`, `wallclock-eval-cost`
- Repositories: 3

Also known as: Force the physics rate to be an integer multiple of control/camera rates and skip the remaining steps / Multi-rate discrete updates via integer-multiple subsampling / Per-sensor update-rate decorator (computes only when accumulated dt exceeds the period)

## Cases

### [PegasusSimulator/PegasusSimulator](../../analyses/PegasusSimulator__PegasusSimulator.md)

- Evidence: [extensions/pegasus.simulator/pegasus/simulator/logic/sensors/sensor.py · Sensor.update_at_rate](https://github.com/PegasusSimulator/PegasusSimulator/blob/e13dc659686b09fffb05275988b70e5dc66983da/extensions/pegasus.simulator/pegasus/simulator/logic/sensors/sensor.py)
- Use in training: Compute sensors and observations slower than physics only at the needed period (use a masked version in batched environments)
- Pitfalls: Resetting accumulated time to 0 lets period error build up (no remainder carried over) - the actual update rate can fall below the setting (inferred)

```
def wrapper(self, state: State, dt: float):
    self._total_time += dt
    if self._total_time >= self._update_period or self._first_update:
        result = fnc(self, state, self._total_time)
        self._total_time = 0.0
```

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- Evidence: [lib/FlightCore/src/modeling.jl · Subsampled](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/modeling.jl), [lib/FlightCore/src/modeling.jl · f_periodic!(::Conditional, ...)](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/modeling.jl)
- Use in training: Run physics at fast dt and control/observation K× slower to cut policy calls and sensor computation (decided by one shared counter)
- Pitfalls: Δt is separate from continuous dt; Inf not allowed (comment)

```
struct Subsampled{D <: ModelDefinition} <: ModelDefinition
    md::D
    K::Int #parent-relative sampling period multiplier
end
(mdl._n[] % mdl._N == 0) && f_periodic!(Unconditional(), mdl, args...)
```

### [jjshoots/PyFlyt](../../analyses/jjshoots__PyFlyt.md)

- Evidence: [PyFlyt/core/aviary.py · Aviary.reset (updates_per_step, all_ratios check)](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/aviary.py), [PyFlyt/core/drones/quadx.py · QuadX.update_control (physics_step % physics_control_ratio), update_last (physics_camera_ratio)](https://github.com/jjshoots/PyFlyt/blob/0b99e281aeb12a0ac070c1db89335f6ba06d65a6/PyFlyt/core/drones/quadx.py)
- Use in training: Tie the policy rate (e.g. 30 Hz) and physics rate (240 Hz) by an integer multiple so one env.step runs the physics substeps in bulk, with control and rendering only on the steps that need them
- Pitfalls: Non-integer ratios raise assert/exception, caught at setup time
- Pitfalls: One agent step = one period of the slowest controller

```
all_control_hz = [int(1.0 / drone.control_period) for drone in self.drones]
self.updates_per_step = int(self.physics_hz / np.min(all_control_hz))
if physics_step % self.physics_control_ratio != 0:
    return
```

