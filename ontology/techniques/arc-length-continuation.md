# Cylindrical/Crisfield arc-length continuation + halve arc length on negative discriminant (`arc-length-continuation`)

- Category: `warm-start-continuation`
- Bottleneck: `correctness-risk`, `iteration-count`
- Repositories: 1

Also known as: Cylindrical/Riks arc-length continuation + halve the arc length when the discriminant is negative

## Cases

### [ONSAS/ONSAS](../../analyses/ONSAS__ONSAS.md)

- Evidence: [src/core/computeDeltaU.m · computeDeltaU](https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/core/computeDeltaU.m)
- Use in training: When generating parameter-sweep data where load control fails (buckling, snap-through), follow the path using the previous solution as the initial value.
- Pitfalls: Determine the predictor sign by the inner product with the previous converged increment or the sign of det(KT) to prevent backtracking along the path

```
while discriminant_not_accepted && num_reductions < 10
  disc = cb^2 - 4 * ca * cc;
  if disc < 0
    incremArcLen = incremArcLen * .5;
```

