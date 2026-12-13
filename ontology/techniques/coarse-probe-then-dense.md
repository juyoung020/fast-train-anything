# Coarse 1° angle-of-attack scan, then a fine 0.25° scan around the maximum (`coarse-probe-then-dense`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Coarse 1-degree angle-of-attack scan, then a fine 0.25-degree scan only around the maximum / Coarse angular-grid probing, then dense rays only in occupied cells

## Cases

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- Evidence: [airfoilEval/xfoil_scan.m · alpha_step_coarse = 1 / alpha_step_fine = 0.25 / alpha_count_fine_CLD = 4](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoilEval/xfoil_scan.m)
- Use in training: Find the location of an expensive sweep with a coarse grid and refine only the region of interest
- Pitfalls: If the coarse and fine maxima differ by over 15 or move by over 2 degrees it is treated as a failure (error_flag) - can be missed on multimodal curves

```
[CLD,CL,alpha_list,~] = xfoil_loop(alpha_start,alpha_end,alpha_step_coarse,miss_threshold,foilname);
[CLD_max_coarse,index_CLD_max_coarse] = max(CLD);
```

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- Evidence: [benchmarks/occupancy_ab.py · Method A (shipped) - probe with the AABB grown by margin = 0.5*tan(grid)*(range+radius)](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/occupancy_ab.py)
- Use in training: Two-stage (coarse occupancy -> dense) sampling in sensor and ray simulation so rays are not wasted on empty space
- Pitfalls: Dilate first in object space (plan A) so targets do not slip between probes; grid dilation (plan B) cannot find missed targets

