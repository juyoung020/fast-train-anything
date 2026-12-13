# Join piecewise-model (atmospheric layer) boundaries with cubic polynomials for smoothness; masks remove branches (`smooth-piecewise-blend`)

- Category: `divergence`
- Bottleneck: `branch-divergence`, `ill-conditioning`
- Repositories: 1

Also known as: Join piecewise-model (atmosphere layers) boundaries smoothly with cubic polynomials and remove branches with masks

## Cases

### [mdolab/openconcept](../../analyses/mdolab__openconcept.md)

- Evidence: [openconcept/atmospherics/atmospherics_data.py · get_mask_arrays, compute_pressures](https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/atmospherics/atmospherics_data.py)
- Use in training: Put piecewise models like standard atmosphere and thrust curves into GPU kernels differentiably continuous and branch-free
- Pitfalls: All branches are computed so compute increases (in exchange for no branching)

```
p_Pa += tropos_mask * (101325 * (1 - 0.0065 * h_m / 288.16) ** 5.2561)
p_Pa += strato_mask * (22632 * np.exp(-9.81 * (h_m - h_trans) / (288 * 216.65)))
p_Pa += smooth_mask * (a * h_m**3 + b * h_m**2 + c * h_m + d)
```

