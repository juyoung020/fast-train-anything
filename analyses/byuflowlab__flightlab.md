# byuflowlab/flightlab analysis

- Repository: https://github.com/byuflowlab/flightlab
- Analyzed commit: `5423d4f472c831121f45c6750f760359cd3d8cb8`
- Relevance: `partial`
- Field: `aerodynamics`, `aircraft-design`, `flight-dynamics`, `education-reference`

## Summary

A Python aerodynamics, stability and propulsion analysis package for the BYU ME 415 aircraft design course. While porting the steady VLM of Julia `VortexLattice.jl` to pure NumPy/SciPy, it cleanly implements memory-capped chunked vectorization, single-LU multi-right-hand-side solving, simultaneous circulation + 5-derivative Biot-Savart contraction, a dependency-group-based version cache, and offline comparison against AVL 3.52 reference values.

## Key performance techniques

### 1. VLM assembly vectorized with 32 MiB memory-capped chunking (`memory-bounded-chunked-vlm`)
- Evidence: [`flightlab/vlm/induced.py`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/induced.py) (`_chunk_rows`, `_ring_block`, `influence_coefficients`)
- Instead of the scalar loop that reuses shared edges like `VortexLattice.jl`, each vortex ring is evaluated independently, removing the Python loop and maximizing NumPy vectorization. At the same time, receiver-point rows are chunked under the `_CHUNK_BYTES = 32 << 20` cap to prevent the memory blow-up of `(m, N, 3)` intermediate tensors on large panels.

### 2. Simultaneous contraction of circulation and 5 stability derivatives in a single geometry pass (`batched-primal-derivative-contraction`)
- Evidence: [`flightlab/vlm/nearfield.py`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/nearfield.py) (`_stack_gamma`, `near_field_forces`), [`flightlab/vlm/induced.py`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/induced.py) (`induced_velocity`)
- The raw circulation `gamma` and the 5 derivatives (`alpha`, `beta`, `p`, `q`, `r`) are stacked into the `(6, N)` array `G` and passed to `induced_velocity` once, and `np.einsum("mnk,gn->gmk", Vb, Gj)` is applied to the geometric influence tensor `Vb` computed per chunk, cutting the number of geometric Biot-Savart evaluations to one sixth.

### 3. Single LU decomposition reuse (`factor-apply-split`) and halving by symmetric mirror panels (`mirror-symmetry-panel-halving`)
- Evidence: [`flightlab/vlm/analyses.py`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/analyses.py) (`steady_analysis`)
- `scipy.linalg.lu_factor(system.AIC)` is performed only once and `lu_solve` is reused for the raw right-hand side and the 5 derivative right-hand sides. Also, in longitudinal analysis the X-Z plane mirror image is used with `symmetric=True`, halving the number of panels.

### 4. Parameter-group version and dependency cache + disk cache (`dependency-versioned-result-cache`)
- Evidence: [`flightlab/cache.py`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/cache.py) (`Watched`, `WatchedDict`, `mode`, `_disk_key`)
- A global monotonic version number is kept per parameter group, and reassigning an identical value (`_same`) does not bump the version. Analysis methods declare the groups they read with `@mode("wing", ...)`, so for example changing the battery mass skips recomputing the aerodynamic VLM, and an optional SHA-256-keyed disk cache is also provided.

### 5. NeuralFoil batched surrogate evaluation and `.dat` parsing cache (`neural-surrogate-batch-eval`)
- Evidence: [`flightlab/foil.py`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/foil.py) (`aero`, `_load_file`)
- `alpha`, `Re`, `n_crit` and `xtr` are broadcast and flattened to 1D and passed to NeuralFoil in one batch, and parsing of bundled airfoil files is cached with `functools.lru_cache(maxsize=None)`.

## Verification and numerical stability

- [`tests/test_avl_verification.py`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/tests/test_avl_verification.py) & [`docs/avl-verification.md`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/docs/avl-verification.md): offline CI comparison against AVL 3.52 reference output JSON (`tests/data/avl_reference.json`). Thanks to the finite core between lifting surfaces (`max(1e-3, 0.05 * chord)`), a near-wake tail converges with only 28 panels (AVL, which has no core, needs 140 panels).
- [`pyproject.toml`](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/pyproject.toml): `filterwarnings = ["error::RuntimeWarning"]` promotes division-by-zero and NaN warnings to test failures, and `_safe_div` implements branch-free division-by-zero protection.
