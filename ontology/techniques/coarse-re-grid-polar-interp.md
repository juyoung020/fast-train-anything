# Fast polars at arbitrary Re by interpolating precomputed, disk-cached T1 polars on a fixed coarse Re grid (10k-3.2M) (`coarse-re-grid-polar-interp`)

- Category: `memory-layout`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Generate arbitrary-Re polars fast by interpolating between precomputed/disk-cached T1 polars on a fixed coarse Re grid (10k-3.2M)

## Cases

### [jxjo/AirfoilEditor](../../analyses/jxjo__AirfoilEditor.md)

- Evidence: [airfoileditor/model/polar_set.py · re_grid_values](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/polar_set.py), [airfoileditor/model/polar_set.py · RE_GRID_T2](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/polar_set.py)
- Use in training: Under Reynolds/Mach conditions that change every step, make evaluation cost constant via log-spaced grid cache interpolation instead of rerunning the aero solver.
- Pitfalls: Coarse-grid linear interpolation error can grow in low-Reynolds regimes where transition/separation behavior changes abruptly

```
RE_GRID_T2 = [10_000, 20_000, 50_000, 100_000, 200_000, 400_000, 800_000, 1_600_000, 3_200_000]
```

