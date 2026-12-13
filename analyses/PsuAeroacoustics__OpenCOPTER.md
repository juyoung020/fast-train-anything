# PsuAeroacoustics/OpenCOPTER

- Commit `063a1424`, D (ldc), MIT, 36 stars. Multirotor aerodynamics: blade element + Huang–Peters inflow + free wake.
- relevance: partial: material on CPU SIMD layout and reduced-order inflow models.

## Speed claims
None (only the phrase "fast and efficient" and a statement that the `-native` build can give "large performance gains").

## Techniques
### 1. 8-wide chunked AoSoA (`chunked-aosoa-autovec`)
```d
enum size_t chunk_size = 8;
alias Chunk = double[chunk_size];
immutable actual_radial_elements = radial_elements%chunk_size == 0 ? radial_elements
    : radial_elements + (chunk_size - radial_elements%chunk_size);
```
- Both `wake.d` and `bladeelement.d` use slice operations in units of `Chunk` → automatic vectorization. README: designed to use auto-vectorization "judiciously".

### 2. SLEEF vector transcendental functions (`vector-math-library`)
- `math/trigonometry.d::acos`: with AVX2, `Sleef_finz_acosd4_u10avx2` 4-wide ×2, otherwise SSE4 2-wide.

### 3. Finite-state inflow ROM (`finite-state-inflow-rom`, `factor-apply-split`)
- `inflow/huangpeters/system.d`: precomputes the L⁻¹M·QS matrix with `LAPACKE_dgetrf` + `cblas_dgemm`.

### 4. @nogc hot path (`nogc-hot-path`), MPI case parallelism (`seeded-independent-run-pool`)

## Verification
- Plots comparing HART II experiments (manual). No automatic tests or performance measurements.

## Anti-patterns
- No numbers behind the performance claims.

## Sources
- https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/config.d
- https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/memory.d
- https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/wake.d
- https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/math/trigonometry.d
- https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/inflow/huangpeters/system.d
- https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/README.md
