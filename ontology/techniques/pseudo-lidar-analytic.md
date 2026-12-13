# Pseudo-lidar fills angular bins with closeness values analytically from object positions instead of raycasts (default); real lidar (mj_ray) optional (`pseudo-lidar-analytic`)

- Category: `model-reduction`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Pseudo-lidar (default) that fills angular bins with 'closeness' values analytically from object positions instead of ray casting; natural lidar (mj_ray) is optional

## Cases

### [PKU-Alignment/safety-gymnasium](../../analyses/PKU-Alignment__safety-gymnasium.md)

- Evidence: [safety_gymnasium/bases/base_task.py · BaseTask._obs_lidar_pseudo / _obs_lidar_natural](https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/bases/base_task.py)
- Use in training: Approximate observation sensors with a geometric formula instead of exact ray casting to cut step cost (fixed-size observations)
- Pitfalls: Ignores occlusion and object size, Python loop over the number of objects

```
z = complex(*self._ego_xy(pos))  # X, Y as real, imaginary components
dist = np.abs(z)
angle = np.angle(z) % (np.pi * 2)
```

