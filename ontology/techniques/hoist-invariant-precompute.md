# Memoize values depending only on fixed optical state (per-wavelength refractive index etc.) during an evaluation epoch; evaluate constant wavelength arrays once and broadcast (`hoist-invariant-precompute`)

- Category: `kernel-structure`
- Bottleneck: `algorithmic-complexity`, `instruction-throughput`, `memory-roundtrip`, `pcie-transfer`, `preprocessing-cost`, `wallclock-eval-cost`
- Repositories: 6

Also known as: Compute intermediates independent of search variables (per-component differences) once and reuse / Compute the context embedding only once outside the reverse-diffusion loop / Hoist per-vortex-segment invariants (c1=Gamma/4pi, c2=r0^2*rc^2, validity) into a serial pre-pass outside the parallel point loop / Memoize values depending only on fixed optical state (per-wavelength refractive index, etc.) over an evaluation epoch, and for constant wavelength arrays evaluate one element and broadcast / Pre-convolve static obstacle covariances with the robot covariance and compute det/inv once at construction, uploaded to GPU / Precompute per-triangle shape-function coefficients, CV edge normals and lengths at geometry generation

## Cases

### [SciML/FiniteVolumeMethod.jl](../../analyses/SciML__FiniteVolumeMethod.jl.md)

- Evidence: [src/geometry.jl · TriangleProperties / FVMGeometry](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/geometry.jl)
- Use in training: Compute geometry and constant quantities once at reset and store as fixed-size tuples; the step kernel only reads.

```
struct TriangleProperties
    shape_function_coefficients::NTuple{9, Float64}
```

### [camUrban/PteraSoftware](../../analyses/camUrban__PteraSoftware.md)

- Evidence: [pterasoftware/_aerodynamics_functions.py · collapsed_velocities_from_line_vortices_kernel (vortex_c1 / vortex_c2 / vortex_valid)](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_aerodynamics_functions.py), [pterasoftware/_unsteady_ring_vortex_lattice_method.py · _calculate_wake_grid_induced_velocities (reused across sub-iterations)](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_unsteady_ring_vortex_lattice_method.py)
- Use in training: For N x M interaction kernels, precompute M-side invariants once to lighten the inner loop.

```
# Pre compute per line vortex quantities in a serial pass. This hoists invariant
# work out of the parallel point loop and correctly counts degenerate filaments,
```

### [leggedrobotics/foci](../../analyses/leggedrobotics__foci.md)

- Evidence: [src/environment/convolution.py · kernel_forward_static (covs_det, covs_inv)](https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/environment/convolution.py)
- Use in training: Compute and upload env constants that do not change during an episode (obstacles, terrain tables) once at reset; step kernels only read them.
- Pitfalls: Changing robot covariance is handled separately by the online kernel (kernel_forward_online)

### [meco-group/campd](../../analyses/meco-group__campd.md)

- Evidence: [src/campd/models/diffusion/model.py · sample._sample (embedded_context = self.context_network(context))](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/models/diffusion/model.py)
- Use in training: Move the encoding of inputs that do not change during rollout (map, obstacles, fixed opponent info) out of the step loop and compute it once.

### [optiland/optiland](../../analyses/optiland__optiland.md)

- Evidence: [optiland/_epoch.py · evaluation_epoch / current](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/_epoch.py), [optiland/surfaces/surface_group.py · SurfaceGroup.trace (_MAX_RAYS_WITHOUT_EPOCH=128)](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/surfaces/surface_group.py)
- Use in training: Cache parameter-derived values (tables, mass matrices) that are invariant during an episode or update at the epoch level
- Pitfalls: The 128 threshold is a measurement from a specific gate scenario - re-measure if the trace code changes
- Pitfalls: A guard compares epoch start and end state with OPTILAND_EPOCH_CHECK=1

```
# For a bundle of up to 128 rays, the regular material cache costs less than the bookkeeping of an epoch.
```

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- Evidence: [src/pysurrogate/dace/fit.py · batch_obj_grad(D)](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py)
- Use in training: Build quantities that do not change over an episode (terrain, geometry, constant matrices) once at reset and reuse in steps.

```
D: Optional precomputed componentwise differences ``(n*n, d)`` of ``X`` in the kernel
    layout. The differences are theta-independent, so a theta search builds them once
```

