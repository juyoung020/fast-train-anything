# Warm-start BOP-DMD bootstrap trials from the initial solution, parallel with Dask (`bagging-warm-start-parallel`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Warm start BOP-DMD bootstrap trials from an initial solution, parallelized with Dask

## Cases

### [PyDMD/PyDMD](../../analyses/PyDMD__PyDMD.md)

- Evidence: [pydmd/bopdmd.py · BOPDMDOperator.compute_operator (e_0 initial optdmd solution, parallel_bagging, Dask Delayed)](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/bopdmd.py), [pydmd/bopdmd.py · _variable_projection](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/bopdmd.py)
- Use in training: For multiple bootstrap/seed solves of the same problem, first solve on the full data as an initial value and parallelize the independent trials.
- Pitfalls: Non-converged trials are excluded with remove_bad_bags, warning on consecutive failures
- Pitfalls: With parallel_bagging=True, failed trials are not retried

