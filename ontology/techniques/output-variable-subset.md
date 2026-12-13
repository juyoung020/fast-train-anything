# track option ('all'/'default'/'none'/field tuple) selects recorded state to shrink history arrays (`output-variable-subset`)

- Category: `postprocessing-reduction`
- Bottleneck: `memory-bandwidth`, `memory-capacity`, `postprocessing-cost`
- Repositories: 2

Also known as: Choose only the states to record in the history with the track option ('all'/'default'/'none'/field tuple) to shrink history arrays / Compute and store only the needed output variables inside the solver, and for long experiments store only the start and end of intervals (store_first_last)

## Cases

### [nasa/fmdtools](../../analyses/nasa__fmdtools.md)

- Evidence: [src/fmdtools/analyze/history.py · History.init_att (get_sub_include(att, track)) / init_dicthist](https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/analyze/history.py), [src/fmdtools/define/container/base.py · BaseContainer.get_track / default_track](https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/define/container/base.py)
- Use in training: Preallocate and store rollout records only for fields used in training and metrics (no full state logging)
- Pitfalls: Variables not recorded cannot be used in later analysis and classification

```
sub_track = get_sub_include(att, track)
if sub_track:
    self[att] = init_dicthist(val, timerange, sub_track)
```

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- Evidence: [packages/pybamm/src/pybamm/solvers/idaklu_solver.py · IDAKLUSolver output_variables / store_first_last](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/src/pybamm/solvers/idaklu_solver.py)
- Use in training: For rollout records, select and store only the observations and rewards used in training inside the device
- Pitfalls: With store_first_last, Hermite interpolation is off and queries inside an interval fall back to linear interpolation

```
output_variables : List of variables to calculate and return. If none are specified then
    the complete state vector is returned (can be very large)
```

