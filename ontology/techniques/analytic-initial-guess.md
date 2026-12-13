# Initial guess from the vacuum (drag-free) analytic solution -> few LM iterations (`analytic-initial-guess`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Vacuum (drag-free) analytic solution as initial guess -> a few LM iterations

## Cases

### [YudoTLE/openballistics](../../analyses/YudoTLE__openballistics.md)

- Evidence: [core/include/openballistics/ballistics.hpp · optimize_launch_direction_impl (vacuum_displacement, Eigen::LevenbergMarquardt<NumericalDiff>)](https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/ballistics.hpp)
- Use in training: When using firing/intercept solutions in rewards or expert policies, starting from an analytic approximation greatly reduces iterations.
- Pitfalls: With NumericalDiff(1e-7), each iteration needs 3 or more trajectory integrations (2 variables + reference)

```
const vector3 vacuum_displacement = target - launch_position
    - platform_velocity * time_of_flight
    - 0.5 * environment.gravity(launch_position) * time_of_flight * time_of_flight;
const angles initial_guess = angles::from_direction(vacuum_displacement);
lm.setFactor(pi * 0.1); lm.setMaxfev(max_iterations);
```

