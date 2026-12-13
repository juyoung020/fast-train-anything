# radarsimx/radarsimpy analysis

## Overview
A radar simulator Python/Cython package. Mesh-target SBR (ray tracing), point targets, inter-radar interference, RCS, LiDAR. The C++/CUDA core `src/radarsimcpp` is a private submodule (gh api 404), so the kernels could not be seen. Instead, `CHANGELOG.md` and `benchmarks/` record the speedup process in great detail: a textbook of "how it was measured and judged". commit ed8310e.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| mesh baseband about 4x (mixed precision) | CHANGELOG 15.5.0 | RTX 3050, error below -113 dBc |
| Point-target and interference GPU 1.1–2.6x, CPU 1.05–4.4x | CHANGELOG 15.5.0 | Error below -145 dBc |
| SBR GPU 1.1–8.2x, CPU 2.9–6.3x, level=sample 10.7→1.7 s | CHANGELOG | RTX 3050 / 16 logical cores, CPU output bit-identical |
| GPU build CPU path 64.9 s → 0.64 s | CHANGELOG | Host OpenMP added |
| sim_rcs 2.69 → 0.23 s | CHANGELOG | Fixed a tile memory-budget bug |
| DEVICE_PARITY build 1.7x slower | CHANGELOG 15.5.0 | GPU=CPU bit match |

Recomputed directly from the baseline JSON: GPU (ball_1m) 1.05× (level=sample) to 7.73× (density 2), CPU 2.89× to 6.54×.

## Techniques
1. **Mixed precision (selective FP64)**: `benchmarks/precision_ab.py` docstring: only absolute distance, delay, gate and waveform phase difference use `H` (double), the rest `L`=`float_t`. Rationale: at 4 km the per-sample distance increment of ~5e-5 m is smaller than a float ulp. In training simulation too, "only accumulating absolute quantities in FP64".
2. **Switching build precision with one typedef**: `includes/type_def.pxd` `ctypedef float float_t`. An FP64 reference build and a fast build from the same source.
3. **Precision A/B script**: capture (npz per build) → compare (dBc relative to the peak). Laptop GPU time varies by a few %, so only differences larger than that are meaningful.
4. **Comparison with a stored reference baseband**: `capture_reference.py`: intentional result changes are reviewed as "how much and where" numbers rather than as a pile of failing asserts.
5. **Peak-relative tolerance**: instead of element-wise comparison, tests use 1e-6 (point targets) / 3e-5 (mesh) relative to the expected signal peak.
6. **Benchmark JSON + comparison**: `bench_sbr.py`: sweeps density/level/tx/rx/model/pulses, with the radarsimpy and radarsimcpp git revs in the environment. `--omp-scaling` runs a subprocess per OMP_NUM_THREADS. It states explicitly that CPU time is meaningless because of OpenMP spin-waits.
7. **Algorithm A/B through a dry_run workload dump**: `occupancy_ab.py`: probe coarse angular cells → dense rays only for occupied cells. A (shipped) = probe with the AABB enlarged by `0.5·tan(grid)·(range+radius)` (no misses, overestimates), B = probe the actual mesh then dilate the grid (tight, can miss). The Python reproduction formula is first compared with A's measured total.
8. **Memory-budget tiles**: the tile ray-count upper bound ignored the byte size of rays → 4.97 GB requested on a 4 GB card → PCIe paging instead of failure. Fixed with a byte budget.
9. **Fixed-capacity overflow as an explicit error**: `[ERROR_PO_LUT_OVERFLOW]`.
10. **Single-module GPU/CPU fallback**: static cudart, CPU when an old GPU is detected, and the CPU path also uses OpenMP and standard sin/cos.
11. **Determinism budget**: GPU atomicAdd order allows ~1e-15, and bit match is a slow-build option.

## Verification and measurement
pytest + C++ gtest (only one per runner), reference npz, bit determinism (CPU), CUDA toolkit CI cache.

## Anti-patterns
- OpenMP missing from the GPU-build host path (20x loss), use of CUDA host sin/cos.
- A count-based tile cap → silent paging.
- Morton voxel centers delete the same triangles: the acceleration structure quietly breaks accuracy.

## Sources
- https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md
- https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/precision_ab.py
- https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/bench_sbr.py
- https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/occupancy_ab.py
- https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/capture_reference.py
- https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/baseline/gpu_after.json
- https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/src/radarsimpy/includes/type_def.pxd
