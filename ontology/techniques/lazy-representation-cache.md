# Track multiple representations (quaternion, Euler, rotation matrix, int/float) with state bits, convert on demand (`lazy-representation-cache`)

- Category: `memory-layout`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Manage several representations (quaternion, Euler, rotation matrix, int/float) with state bits and convert only on request

## Cases

### [paparazzi/paparazzi](../../analyses/paparazzi__paparazzi.md)

- Evidence: [sw/airborne/math/pprz_orientation_conversion.h · OrientationReps.status / orientationSetQuat_i](https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/airborne/math/pprz_orientation_conversion.h)
- Use in training: When a CPU environment needs several attitude representations in observations, convert only what is actually requested to cut redundant trigonometric computation
- Pitfalls: In GPU batch processing, state bits differ per entity and cause branch divergence (inferred)

```
When a getter is used to get a certain representation, the status bit is checked to see if
the current value is already available in the desired orientation representation.
If the desired representation is not available, it will be calculated.
When a setter is used ... all status bits are cleared, and only the status bit for the set representation is set.
```

