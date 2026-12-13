# Parameterize control sequences by spline knots (num_spline_points) to cut search dimension (`spline-policy-parameterization`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `sample-efficiency`
- Repositories: 1

Also known as: Parameterize control sequences by spline knots (num_spline_points) to reduce search dimension

## Cases

### [google-deepmind/mujoco_mpc](../../analyses/google-deepmind__mujoco_mpc.md)

- Evidence: [mjpc/spline/spline.h · TimeSpline](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/spline/spline.h), [mjpc/planners/sampling/planner.cc · policy.plan.SetInterpolation(interpolation_)](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/sampling/planner.cc)
- Use in training: Place action-sequence optimization/exploration noise on knots rather than every step for smooth, low-dimensional search.

