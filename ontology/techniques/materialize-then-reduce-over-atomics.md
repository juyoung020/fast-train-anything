# Instead of all threads atomic_add to one Jacobian address, write unique slots in a (point x obstacle) buffer and reduce with array_sum(axis=1) (`materialize-then-reduce-over-atomics`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `memory-roundtrip`
- Repositories: 1

Also known as: Jacobian where all threads atomic_add to the same address rewritten so each writes its own slot of a (points x obstacles) buffer, then reduce with array_sum(axis=1)

## Cases

### [leggedrobotics/foci](../../analyses/leggedrobotics__foci.md)

- Evidence: [src/environment/convolution.py · kernel_jacobian_static](https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/environment/convolution.py)
- Effect: claim: ~19x faster than atomic accumulation; source: src/environment/convolution.py; conditions: num_points=1, ~570k obstacles
- Use in training: When there are few output slots and hundreds of thousands of contributing threads (reward sums, loss aggregation), an intermediate buffer + tree reduction is much faster than atomic accumulation.
- Pitfalls: Buffer = points x obstacles x 12 B (6.5 MB for 1 point, 160 MB for 25) — if it grows, chunk obstacles instead of going back to atomics

```
Thread grid: (num_points, num_obstacles). Each thread owns a unique
(m, n) slot in `grad_means` -- no atomics, no contention. The caller
reduces over n (see _JacobianStatic.eval).
...
num_obstacles threads races to add into the SAME memory location --
measured ~19x slower than materialising the full (num_points,
num_obstacles) buffer and reducing it with wp.utils.array_sum(axis=1).
```

