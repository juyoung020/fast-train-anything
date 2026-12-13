# Precompute expensive analyses on a grid and replace them with an interpolating surrogate (`offline-grid-surrogate`)

- Category: `model-reduction`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Run expensive analysis on a grid ahead of time and replace it with an interpolation surrogate

## Cases

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- Evidence: [RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/train_VLM_surrogates.py · train_model](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/train_VLM_surrogates.py), [RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/build_VLM_surrogates.py · build_surrogate](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/build_VLM_surrogates.py), [RCAIDE/Library/Mission/Common/Pre_Process/aerodynamics.py · aerodynamics](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Mission/Common/Pre_Process/aerodynamics.py)
- Use in training: Tabulate expensive submodels such as aerodynamics/propulsion on a grid once before training, so env steps only do lookups
- Pitfalls: Grid is coarse at 7 AoA x 11 Mach; subsonic and supersonic are fitted separately and transonic is stitched separately
- Pitfalls: fill_value=None, so linear extrapolation outside the grid
- Pitfalls: Surrogate and vortex distribution are shared with the previous segment instead of retraining per segment

```
AoAs  = np.atleast_2d(np.tile(AoA,len_Mach).T.flatten()).T
Machs = np.atleast_2d(np.repeat(Mach,len_AoA)).T
...
surrogates.Clift_alpha = RegularGridInterpolator((AoA_data, mach_data), training.Clift_alpha,
                             method='linear', bounds_error=False, fill_value=None)
```

