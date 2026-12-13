# jxjo/AirfoilEditor analysis

## Overview
A Python/PyQt6 airfoil viewer, editor and optimization GUI application. It provides Bezier/B-Spline/CST-Kulfan shape editing and a Xoptfoil2 optimization UI, and from version 5 it introduced a NeuralFoil neural surrogate built in with pure NumPy, multi-Re batch inference, an XFOIL disk cache and coarse-Re-grid interpolation, greatly speeding up interactive polar analysis. relevance: partial.

## Speed claims
| Method | Polar type | Time | Source |
|---|---|---:|---|
| XFOIL (`worker` asynchronous background) | T1/T2 | ~1–5 s | `README.md` |
| NeuralFoil (pure NumPy synchronous inference) | T1 (fixed Re) | ~10 ms (100–500x) | `README.md` |
| NeuralFoil (pure NumPy synchronous inference) | T2 (constant lift) | ~100 ms | `README.md` |

## Techniques
- **Neural surrogate + Mahalanobis confidence gate (`neural-surrogate-solver-replacement`)**: `core_api.py` infers 8+8 CST-Kulfan parameters plus angle of attack and Re with a pure NumPy MLP, penalizes OOD confidence by the squared Mahalanobis distance to the 25-dimensional training latent space, and then masks points below `MIN_CONFIDENCE=0.5`.
- **Multi-Re vectorized batch inference (`multi-re-vectorized-surrogate-batch`)**: `get_polar_data_sets` of `nf_driver.py` bundles polars of several Reynolds numbers with matching `t1_batch_key` into one `(N_re * N_alpha, 25)` matrix with `np.tile`/`np.repeat`, processes them in a single inference call, and restores them by slicing.
- **Warm-start continuation T2 sweep (`warm-started-continuation-sweep`)**: `_predict_T2` passes the previous converged angle of attack as the initial value of the next `cl_target`, stops on the first failure without a cold-start retry, and refines only the `[last_cl, failed_cl]` boundary.
- **Weight preloading (`eager-npz-weight-preload`)**: `core_api.py` loads the `.npz` weights and the inverse of the input-distribution covariance into memory at import time, removing per-inference disk I/O.
- **Coarse-Re-grid cache interpolation (`coarse-re-grid-polar-interp`)**: `polar_set.py` file-caches XFOIL polars to disk on a log-spaced `RE_GRID_T2` (10k~3.2M), and interpolates between neighboring grid points for an arbitrary Re.

## Verification and measurement method
No automated numerical verification suite is visible; the UI log (`time.perf_counter`) prints NeuralFoil inference time in ms and screens OOD with the Mahalanobis confidence.

## Anti-patterns
- `core_api.py` loads all 8 sizes (`xxsmall`~`xxxlarge`) of `.npz` immediately at import, causing unused-model memory and startup delay.
- Every `get_aero_from_kulfan_parameters` call sorts `layer_indices` by parsing dictionary key strings, and calls `net()` twice instead of merging `x` and `x_flipped` for symmetry enforcement into one batch.

## Sources
- https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/README.md
- https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/nf_driver.py
- https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/neuralfoil_core/neuralfoil/core_api.py
- https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/polar_set.py
- https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/match_runner.py
