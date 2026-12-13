# UIUC-ESDL/SPI2py analysis (relevance: partial)

## Overview
OpenMDAO+JAX framework that simultaneously optimizes component placement, pipe routing and thermal analysis. Commit `f0cf584`. No speed claims.

## Techniques
1. **KS constraint aggregation** `models/utilities/aggregation.py::kreisselmeier_steinhauser_max`: shifting by the maximum prevents exp overflow, rho=100.
2. **Fixed-shape projection** `models/projection/projection.py::project_component`: the kernel is applied to every grid so the array shape is invariant to object motion → no JAX retracing or OpenMDAO size changes.
3. **Matrix-free partial derivatives based on JAX jvp/vjp** `API/projection.py::compute_jacvec_product`.
4. chex checks are separated with the `debug_checks` flag.

## Anti-patterns
`cg(K_ff, rhs)` of `physics/distributed/solver.py` holds tolerance and preprocessing defaults. numpy↔jax conversion in each component.

## Sources
- https://github.com/UIUC-ESDL/SPI2py/blob/f0cf58413cee49140ca71bf166cdba02e1a57f4e/src/SPI2py/models/utilities/aggregation.py
- https://github.com/UIUC-ESDL/SPI2py/blob/f0cf58413cee49140ca71bf166cdba02e1a57f4e/src/SPI2py/models/projection/projection.py
- https://github.com/UIUC-ESDL/SPI2py/blob/f0cf58413cee49140ca71bf166cdba02e1a57f4e/src/SPI2py/API/projection.py
