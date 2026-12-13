# viccuad/avian_fdm

## Overview
A 6DoF flight dynamics model (FDM) plugin on Bevy/Avian. Per-region aerodynamic coefficients (scalar, 1D and 2D tables), Viterna stall extrapolation, and propulsion and atmosphere models. The performance-limit tests and JSBSim fixture comparison are valuable as habits for developing training environments. relevance: partial.

## Speed claims
None (only test upper bounds: scalar query <100 ns, 1D <300 ns and so on, about 40x the expectation).

## Techniques
1. **Table binary-search interpolation** (table-interp-search): `aero_coeff/interpolation.rs` `bilerp`, clamp flag.
2. **Hot-path performance limit tests** (ci-perf-gate, new): `tests/perf_limits.rs`: median ns, black_box, coverage builds excluded.
3. **JSBSim trajectory fixture comparison** (reference-parity-test).
4. **Viterna extrapolation** (viterna-post-stall-extrapolation, new).

## Sources
- https://github.com/viccuad/avian_fdm/blob/be5cd30eacc7de1976fc33e9c679df259b845c45/tests/perf_limits.rs
- https://github.com/viccuad/avian_fdm/blob/be5cd30eacc7de1976fc33e9c679df259b845c45/src/components/aero_coeff/interpolation.rs
- https://github.com/viccuad/avian_fdm/blob/be5cd30eacc7de1976fc33e9c679df259b845c45/avian_fdm_j3cub_jsbsim/tests/jsbsim_comparison.rs
- https://github.com/viccuad/avian_fdm/blob/be5cd30eacc7de1976fc33e9c679df259b845c45/src/components/aero_coeff/viterna.rs
