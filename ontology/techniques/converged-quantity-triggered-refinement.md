# Move to the next resolution when outputs of interest (CD, CL) are within 1 % relative of the previous 2 levels (max level cap) (`converged-quantity-triggered-refinement`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Move to the next resolution when the output of interest (CD, CL, etc.) is within 1 % relative to the previous 2 stages (with a cap on the maximum stage count)

## Cases

### [nasa/pyrefine](../../analyses/nasa__pyrefine.md)

- Evidence: [pyrefine/controller/monitor_quantity.py · ControllerMonitorQuantity._monitored_quantities_are_converged](https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/controller/monitor_quantity.py), [pyrefine/controller/monitor_forces.py · ControllerMonitorForcesFUN3D](https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/controller/monitor_forces.py)
- Use in training: Decide curriculum stage transitions by relative-change convergence of a target metric rather than fixed steps (same family as objective-based-convergence).

```
self.maximum_steps_per_complexity = 20
self.relative_tolerance = 0.01
return np.all(normalized_differences < self.relative_tolerance)
```

