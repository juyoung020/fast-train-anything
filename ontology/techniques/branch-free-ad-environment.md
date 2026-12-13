# Branch-free scalar-template atmosphere/gravity/frame-transform models to minimize AD/EKF tape re-recording (`branch-free-ad-environment`)

- Category: `differentiation`
- Bottleneck: `branch-divergence`, `recompilation`
- Repositories: 1

Also known as: Branch-free atmosphere, gravity and coordinate-transform models based on scalar templates minimize AD and EKF tape re-recording

## Cases

### [onurtuncer/Aetherion](../../analyses/onurtuncer__Aetherion.md)

- Evidence: [README.md · Environment Models](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/README.md), [Aetherion/FlightDynamics/Policies/PolicyConcepts.h · PolicyConcepts](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/FlightDynamics/Policies/PolicyConcepts.h)
- Use in training: In environment models that are targets of automatic differentiation, GPU kernels and EKF linearization, remove interval branches to reduce tape invalidation and warp divergence.
- Pitfalls: The smooth-interval approximation error must be checked against validation cases to be within physical tolerance

```
// Branch-free formulations designed for AD and Kalman filtering
```

