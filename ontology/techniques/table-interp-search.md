# Binary/uniform grid index search, shared axis index (`table-interp-search`)

- Category: `memory-layout`
- Bottleneck: `algorithmic-complexity`, `branch-divergence`, `cache-miss`, `python-overhead`, `wallclock-eval-cost`
- Repositories: 11

Also known as: Binary search on uniform (linear/log) grids + bicubic or Taylor-series extrapolation (TTSE) table interpolation / Data-kit response surface - choose among linear, RBF, RBF-map and RBF-linear interpolation per column / Gain-scheduled PID/LQR gains via HDF5 grid + interpolated lookup / Interpolate engine-deck (Mach, altitude, throttle) tables with a structured/semi-structured grid metamodel, with throttle normalization and idle extrapolation preprocessing / Load aerodynamic coefficient tables once at import and fix them as interpolator objects / Look up 1D/2D aerodynamic-coefficient tables by partition_point binary search + bilinear interpolation, clamping and flagging out-of-range values / Replace drag and stability computation with Mach x angle-of-attack CSV table interpolation / Table interpolation by linear search (O(n)) + endpoint clamping (no extrapolation) / Table-function interpolation index with bisect for scalars and searchsorted for arrays / Trilinear and bilinear interpolation of hifi F-16 coefficient tables (searchsorted) / searchsorted-style bracketing + index sharing among coefficients on the same axis

## Cases

### [CoolProp/CoolProp](../../analyses/CoolProp__CoolProp.md)

- Evidence: [src/Backends/Tabular/BicubicBackend.h · BicubicBackend (precomputed 16x16 inverse A^{-1})](https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/src/Backends/Tabular/BicubicBackend.h), [src/Backends/Tabular/TTSEBackend.h · TTSEBackend](https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/src/Backends/Tabular/TTSEBackend.h)
- Effect: claim: About 4x vs v4; source: Web/coolprop/Tabular.rst; conditions: low-level interface
- Use in training: Replace expensive models (atmosphere, propulsion, aero coefficients) with precomputed tables + bicubic coefficients (16 precomputed per cell)
- Pitfalls: Default 200x200 grid has coarse cells near the critical point (about 14 K for CO2), the main error source
- Pitfalls: Accuracy drops sharply in cells crossing a phase boundary

### [JSBSim-Team/jsbsim](../../analyses/JSBSim-Team__jsbsim.md)

- Evidence: [src/math/FGTable.cpp · FGTable::GetValue(double key) — This is a linear search, the algorithm is O(n)](https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/math/FGTable.cpp)
- Use in training: When porting table-based aero, change the search method but keep clamp and interpolation formulas
- Pitfalls: on GPU linear search diverges as iteration counts differ per instance — replace with binary/uniform-grid indexing (inferred, see our port's technique)
- Pitfalls: the port must keep identical endpoint clamping to pass bitwise comparison

```
if (key <= Data[2]) return Data[3];
else if (key >= Data[2*nRows]) return Data[2*nRows+1];
unsigned int r = 2;
while (Data[2*r] < key) r++;
```

### [OpenMDAO/Aviary](../../analyses/OpenMDAO__Aviary.md)

- Evidence: [aviary/subsystems/propulsion/engine_deck.py · EngineDeck._normalize_throttle / _extrapolate (packed_data)](https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/subsystems/propulsion/engine_deck.py), [aviary/utils/data_interpolator_builder.py · build_data_interpolator (method='slinear', structured)](https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/utils/data_interpolator_builder.py)
- Use in training: Normalize and pack propulsion/aerodynamics tables for grid interpolation (same as table interpolation in RL sims)
- Pitfalls: slinear has discontinuous derivatives - affects convergence of gradient-based optimization (inferred)

```
# Builder for openMDAO metamodel components ... structured grid format if possible,
# otherwise a semistructured grid is assumed.
```

### [RocketPy-Team/RocketPy](../../analyses/RocketPy-Team__RocketPy.md)

- Evidence: [rocketpy/mathutils/_calc/polation_1d.py · bisect_left / np.searchsorted + clip](https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/rocketpy/mathutils/_calc/polation_1d.py)
- Use in training: Split scalar and vector paths in thrust/aerodynamics table interpolation to reduce Python overhead.

### [TensorAeroSpace/TensorAeroSpace](../../analyses/TensorAeroSpace__TensorAeroSpace.md)

- Evidence: [tensoraerospace/aerospacemodel/f16/nonlinear/angular/aero.py · _interp_cx](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/aerospacemodel/f16/nonlinear/angular/aero.py)
- Use in training: Load tables in advance, but move large-volume training steps to batched queries or GPU table interpolation.
- Pitfalls: Scalar queries that create np.array([[...]]) and convert to float on every call carry large Python overhead per call (_interp3)
- Pitfalls: Unlike MATLAB csaps (smoothing spline) this is an interpolating spline, so grid points differ by ~1e-4 and trajectories are not bit-identical (module docstring)

```
_cx = np.load(AERO_TABLE_DIR / "getcx.npz")
_interp_cx = RegularGridInterpolator(
    (_cx_alpha1, _cx_beta1, _cx_fi1), _cx["Cx1"], method="cubic", bounds_error=False)
```

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- Evidence: [lib/FlightPhysics/src/control.jl · build_interps](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightPhysics/src/control.jl)
- Use in training: Store offline LQR designs as tables and only interpolate at runtime, removing Riccati solves from the loop (usable as expert policy / baseline controller)
- Pitfalls: Flat extrapolation outside the grid

```
(mode, scaling) = length(r) > 1 ? (BSpline(Linear()), r) : (NoInterp(), 1:1)
interps = [extrapolate(scale(interpolate(getproperty(nt_points, p), tuple(mode...)), scaling...), Flat())
```

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- Evidence: [jsbsim_f16_cuda/fused_core.py · bracket / lerp_t / interp2 / _aero_code (a1i, a2r)](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py)
- Use in training: When many coefficients share an axis (aero/engine tables), find the axis index once and reuse it across all tables.

```
code.append(f"    int a1i{i}; REAL a1t{i}; bracket(A1BP{i}, {n}, X_{var}, a1i{i}, a1t{i});\n")
```

### [nasa/cape](../../analyses/nasa__cape.md)

- Evidence: [cape/dkit/rdb.py · RESPONSE_METHODS / RBF_METHODS](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/dkit/rdb.py)
- Use in training: Build a CFD aerodynamic database as an RBF/linear response surface and query it in flight sims

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- Evidence: [core/src/main/java/info/openrocket/core/aerodynamics/LookupTableDragCalculator.java · calculateDrag (table.interpolate(mach, aoaDegrees, "cd"))](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/aerodynamics/LookupTableDragCalculator.java), [core/src/main/java/info/openrocket/core/aerodynamics/LookupTableStabilityCalculator.java · LookupTableStabilityCalculator](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/aerodynamics/LookupTableStabilityCalculator.java)
- Use in training: A pattern that swaps per-component Barrowman computation for one table lookup - keep the coefficient table resident in the same structure in GPU environments.
- Pitfalls: The axial transform polynomials (AXIAL_POLY1/2) are computed once in a static block - changing only the table does not change that approximation

### [viccuad/avian_fdm](../../analyses/viccuad__avian_fdm.md)

- Evidence: [src/components/aero_coeff/interpolation.rs · bilerp](https://github.com/viccuad/avian_fdm/blob/be5cd30eacc7de1976fc33e9c679df259b845c45/src/components/aero_coeff/interpolation.rs)
- Use in training: Do aerodynamic-table queries by binary search over contiguous f32 arrays to bound per-step cost to tens to hundreds of ns.
- Pitfalls: Clamp occurrences are recorded in CoeffFlags to log silent extrapolation (clamp_flagged, log_new_clamps)

```
.partition_point(|&r| r <= angle_rad)
...
.partition_point(|&c| c <= re)
```

### [xuecy22/AeroPlanax](../../analyses/xuecy22__AeroPlanax.md)

- Evidence: [envs/core/simulators/fighterplane/aero_data.py · trilinear_interp / bilinear_interp / linear_interp (jnp.searchsorted)](https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/envs/core/simulators/fighterplane/aero_data.py)
- Use in training: Table interpolation is cheaper if the axis index is computed once and reused across several tables.
- Pitfalls: searchsorted is repeated per table - axis (alpha, beta) indices are not shared

