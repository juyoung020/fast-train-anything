# paparazzi/paparazzi

commit `ce78ac50bb9aeddd46d1895672ca706d53cc5207` · GPL-2.0 · C/OCaml · relevance: partial

## Overview
A UAV autopilot (airborne C), ground station (OCaml), NPS SITL simulation (`sw/simulator/nps/nps_fdm_jsbsim.cpp` etc.), and code generator (`sw/tools/generators/*.ml`). No training-speedup code.

## Speed claims
None.

## Techniques
1. **XML → C constant header generation (codegen-from-model)**: `gen_airframe.ml` `define_integer` also outputs real numbers as NUM/DEN fractional constants, and the build stops if a unit conversion fails. `gen_modules.ml` and `gen_periodic.ml` generate the module periodic-call code.
2. **Lazy attitude-representation conversion (lazy-representation-cache, new technique)**: `math/pprz_orientation_conversion.h` `OrientationReps.status` bits. The getter converts only when the bit is absent, and the setter clears the bits.
3. **Fixed-point BFP (fixed-point-bfp-math, new technique)**: `math/pprz_algebra_int.h` `INT32_POS_FRAC 8`, `INT32_QUAT_FRAC 15`, `INT32_ANGLE_FRAC 12` and others: fractional bits per physical quantity.
4. **WLS active-set control-allocation warm start (solver-warm-start)**: `math/wls/wls_alloc.c` `wls_alloc(WLS_p, B, u_guess, W_init, imax)`: reuses the previous solution and working set, limits the worst-case time with `imax` (default 100), QR solve.

## Use in training
When putting control allocation or filters into an environment: warm start + an iteration cap, lazy conversion of the observation attitude representation (CPU), and verification of a fixed-point path for the deployment MCU.

## Sources
- https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/airborne/math/pprz_orientation_conversion.h
- https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/airborne/math/wls/wls_alloc.c
- https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/airborne/math/pprz_algebra_int.h
- https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/tools/generators/gen_airframe.ml
