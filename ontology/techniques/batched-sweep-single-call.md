# Stack all grid conditions into one array and evaluate in a single analysis call (`batched-sweep-single-call`)

- Category: `vectorization`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Stack all grid conditions into one array and evaluate in a single analysis

## Cases

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- Evidence: [RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/train_VLM_surrogates.py · train_model](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/train_VLM_surrogates.py), [RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/compute_wing_induced_velocity.py · compute_wing_induced_velocity](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/compute_wing_induced_velocity.py)
- Use in training: Instead of Python loops, stack the condition axis as the first dim and build the table with one NumPy broadcast
- Pitfalls: 3D array (n_mach, panels, panels), so memory is panels squared x number of conditions

```
conditions.freestream.mach_number    = Machs
conditions.aerodynamics.angles.alpha = np.ones_like(Machs)*AoAs
# induced velocity: U = np.zeros((n_mach, shape[1], shape[2]), dtype=np.float32)
```

