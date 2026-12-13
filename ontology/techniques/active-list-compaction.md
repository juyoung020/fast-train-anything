# Compact active particles into a contiguous list via prefix sum of active flags; later kernels launch only for the active count (`active-list-compaction`)

- Category: `divergence`
- Bottleneck: `algorithmic-complexity`, `branch-divergence`
- Repositories: 1

Also known as: Compact only active particles into a contiguous list with a prefix sum of the active flags so later kernels launch for only the active count

## Cases

### [projectchrono/chrono](../../analyses/projectchrono__chrono.md)

- Evidence: [src/chrono_fsi/sph/physics/SphCollisionSystem.cu · fillActiveListD](https://github.com/projectchrono/chrono/blob/795dff3cc702996b03ac7bac1fa8042d1eb2c81f/src/chrono_fsi/sph/physics/SphCollisionSystem.cu)
- Use in training: Compute only live entities (compaction instead of empty lanes)

```
if (extendedActivityIdD[tid] == 1) { uint writePos = prefixSum[tid]; activeListD[writePos] = tid; }
```

