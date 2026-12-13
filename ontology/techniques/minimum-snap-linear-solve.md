# Gather piecewise-polynomial (8-coefficient) boundary conditions into one linear system A c = b and solve by least squares (`minimum-snap-linear-solve`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Gather segment-polynomial (8 coefficients) boundary conditions into a single linear system A c = b and solve by least squares

## Cases

### [Mdhvince/UAV-Autonomous-control](../../analyses/Mdhvince__UAV-Autonomous-control.md)

- Evidence: [uav_ac/planning/minimum_snap.py · MinimumSnap._generate_trajectory(method="lstsq"), _compute_spline_parameters](https://github.com/Mdhvince/UAV-Autonomous-control/blob/3c80bf022a62cb3e6eb5909a73e9d9b98ce8acfe/uav_ac/planning/minimum_snap.py)
- Use in training: Generate reference trajectories (expert demos, curriculum targets) cheaply as a closed-form linear system
- Pitfalls: On collision, insert a midpoint and re-solve everything (from scratch each iteration)
- Pitfalls: Fixed time allocation (based on mean speed, 1.5x at both ends)

