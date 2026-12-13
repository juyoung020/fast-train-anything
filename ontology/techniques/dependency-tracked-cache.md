# out_of_date flag and serial number per result; upstream changes invalidate only downstream (lazy recompute) (`dependency-tracked-cache`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Out_of_date flag and serial number per computed result, invalidating only downstream on upstream change (lazy recomputation)

## Cases

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- Evidence: [systems/framework/cache.h · CacheEntryValue (serial number, out_of_date flag, DependencyTicket)](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/systems/framework/cache.h)
- Use in training: Recompute derived quantities used for observations and rewards (mass matrix, kinematics) only when the state changes.
- Pitfalls: The invalidation propagation itself has overhead - in small systems just recomputing may be faster

