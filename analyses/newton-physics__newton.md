# newton-physics/newton — a collection of Warp-based GPU physics engines

## Overview
On top of a common Model/State/SolverBase: MuJoCo Warp, Kamino, Steel, VBD, MPM, Style3D, Featherstone, XPBD, Semi-Implicit. Rigid-body velocity is MJWarp's job. The value unique to this repository is contact reduction and the performance guide.

## Speed claims
No numbers in the repository.

## Techniques
1. **Contact reduction** (`geometry/contact_reduction*.py`): (a) normal bins (faces of a rhombic dodecahedron) × 6 2D-direction extreme points → support polygon, (b) maximum depth per bin, (c) maximum depth per virtual voxel. For mesh-mesh (SDF), a `(shape_a, shape_b, bin_id)`-keyed hash table (`GlobalContactReducer`). Constants in `wp.static`.
2. **float_flip + atomic_max**: build a mask from the sign bit to turn float → order-preserving uint, (depth|index) uint64 → one `atomic_max` gives the argmax. Atomics only after a pre-read comparison (less contention).
3. **Performance guide** (`docs/guide/performance.rst`): separate result-preserving from result-changing changes, a baseline run, check NaN, overflow and accuracy, warm-up → sync → batch → sync, no internal host timers, distinguish units, Nsight Systems → Compute (separate node tracing).
4. **CI**: ASV on every PR on AWS GPUs.

## Sources
- https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/newton/_src/geometry/contact_reduction.py
- https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/newton/_src/geometry/contact_reduction_global.py
- https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst
- https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/asv/benchmarks/simulation/bench_mujoco.py
