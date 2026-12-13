# sandialabs/sdynpy

## Overview
Sandia's structural dynamics library (modal test processing, FRF, finite-element reduction, test simulation). Pure Python with NumPy/SciPy. Partly related to training speedup: model-reduction ideas for putting flexible-body simulation into an RL environment.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None | - | - |

## Techniques
1. **Modal and substructure reduction**: `core/sdynpy_system.py::reduce_guyan` (static condensation `-K_dd^{-1}K_da`), `reduce_craig_bampton` (boundary DOFs + fixed-boundary modes), `reduce_dynamic`. Pitfall: Guyan loses high frequencies.
2. **Partial eigensolution**: only the needed modes with `eigh(K, M, subset_by_index, subset_by_value)`.
3. **Batched linear solves over frequency**: `signal_processing/sdynpy_frf.py::timedata2frf`: H1/H2/Hv estimation with einsum cross spectra + batched `np.linalg.solve`. `core/sdynpy_shape.py::compute_frf` does modal superposition in one einsum line 'mo,mi,fm->oif'.
4. **Exact integration of linear state space**: `System.time_integrate` uses `scipy.signal.lsim`.

## Verification and measurement
- tests/ pytest. No performance measurements.

## Anti-patterns
- None (not a performance-oriented repository).

## Sources
- https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/core/sdynpy_system.py
- https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/signal_processing/sdynpy_frf.py
- https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/core/sdynpy_shape.py
