# Evaluate event/sensor sample times by dense_output interpolation after the adaptive step passes, instead of forcing time nodes (`event-overshoot-dense-interp`)

- Category: `divergence`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Do not split event and sensor sample times into forced time nodes - evaluate by dense_output interpolation after the adaptive step has passed

## Cases

### [RocketPy-Team/RocketPy](../../analyses/RocketPy-Team__RocketPy.md)

- Evidence: [rocketpy/simulation/flight.py · Flight.__init__(time_overshoot=True), __process_overshootable_nodes, __setup_phase_time_nodes](https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/rocketpy/simulation/flight.py)
- Effect: claim: Significantly reduces run time in some cases; source: rocketpy/simulation/flight.py; conditions: When trigger sampling is dense
- Use in training: In sims with high-frequency sensor and control samples, do not tie integrator steps to the sample period and produce observations by interpolation to reduce the integration step count.
- Pitfalls: If the state changes after an event (parachute deployment), integration must restart at the interpolated time

```
if self.time_overshoot is False:
    phase.time_nodes.add_parachutes(self.parachutes, phase.t, phase.time_bound)
    phase.time_nodes.add_sensors(self.rocket.sensors, phase.t, phase.time_bound)
...
interpolator = phase.solver.dense_output()
self.y_sol = interpolator(self.t)
```

