# leadsgroup/RCAIDE_LEADS analysis

- Repository: https://github.com/leadsgroup/RCAIDE_LEADS (AGPL-3.0, 40 stars), commit read `5d80bd50`
- Relevance: partial. With over 3,200 files, only the mission solver, VLM, surrogates and the optimization Nexus were read.

## Overview
The successor aircraft design code to SUAVE. The mission is divided into segments, each segment's state is treated as unknowns at Chebyshev control points (16 by default), and residuals (force balance, etc.) are solved at once with SLSQP or fsolve. For aerodynamics, instead of running VLM directly, it looks up a linearly interpolated surrogate precomputed on an angle-of-attack × Mach grid.

## Speed claims
No numeric speed claims were found in the README and documentation.

## Techniques
1. **Chebyshev pseudospectral discretization** (`pseudospectral-mission-discretization`): `chebyshev_data` builds cosine-spaced points x, differentiation matrix D, and integration matrix I = inv(D[1:,1:]). Derivatives and integrals are obtained by matrix products with no time-integration loop.
2. **Choosing the solver by problem structure** (`algo-selection-optimize-vs-rootfind`): square systems use fsolve, otherwise SLSQP (+ energy objective).
3. **Scaling by the magnitude of the initial value** (`decision-variable-scaling`): `10**ceil(log10|x0|)`.
4. **Skipping re-evaluation for the same input** (`objective-memo-cache`): `Nexus.evaluate`.
5. **Offline grid surrogate** (`offline-grid-surrogate`): 7 angles of attack × 11 Mach numbers are computed once to build `RegularGridInterpolator(linear)`. Subsonic and supersonic are trained separately and transonic is bridged by blending. The surrogate is shared between segments (`Pre_Process/aerodynamics.py`).
6. **Evaluating grid conditions at once** (`batched-sweep-single-call`): conditions are stacked with tile/repeat and VLM is called only once. The induced-velocity array has shape (n_mach, panels, panels).
7. **FP32 VLM** (`fp32-default`): panel coordinates and influence coefficients are kept as float32. The documentation notes "float64 uses a lot of memory".
8. **pickle disk cache** (`offline-artifact-disk-cache`): training data is saved with `<vehicle>_<aero>_aero_training_data.pkl`.

Use in training: build expensive submodels into grid tables before training and only look them up in the environment step. Take the cache key from an input hash.

## Verification and measurement
- `VnV/test_automatic_regression.py` runs dozens of Verification scripts.
- In `VnV/Validation`, CRM aerodynamics, Navion stability, and B787 payload-range are compared with public data.
- There is no performance benchmark.

## Anti-patterns
- The cache file name is only the aircraft tag, so stale data is used even after the geometry changes (it only prints guidance to "delete the file and rerun").
- stdout is redirected to devnull during the solve and is not restored if an exception occurs.
- The surrogate grid is sparse (7×11) and extrapolates linearly outside the grid.

## Sources
- https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Mission/Solver/converge.py
- https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Utilities/Chebyshev/chebyshev_data.py
- https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/train_VLM_surrogates.py
- https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/compute_wing_induced_velocity.py
- https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Framework/Optimization/Common/Nexus.py
- https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Framework/Analyses/Aerodynamics/Vortex_Lattice_Method.py
