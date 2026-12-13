# Solve both right-hand sides of arc-length continuation in one backslash (`multi-rhs-single-factorization`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Solve both arc-length right-hand sides together with a single backslash

## Cases

### [ONSAS/ONSAS](../../analyses/ONSAS__ONSAS.md)

- Evidence: [src/core/computeDeltaU.m · computeDeltaU](https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/core/computeDeltaU.m)
- Use in training: Share the factorization when solving several right-hand sides (residual, load direction, sensitivity) with the same tangent matrix.

```
aux = systemDeltauMatrix \ systemDeltauRHS;
deltauast = aux(:, 1);
deltaubar = aux(:, 2);
```

