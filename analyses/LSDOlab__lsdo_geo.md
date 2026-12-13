# LSDOlab/lsdo_geo analysis

## Overview
LSDO Lab's package for shape modeling and parametrization (B-splines, FFD, cross-section parametrization, assemblies). Differentiable through CSDL graphs. relevance: partial.

## Speed claims
None.

## Techniques
- **Constant KKT prefactored inverse (constant-kkt-prefactor)**: `ParameterizationSolver(constant_kkt=True)` → KKT assembly and `np.linalg.inv` (pinv on failure) in `setup_constant_kkt`, and `csdl.matvec` once per evaluation.
- **Exact Hessian injection (exact-hessian-injection-qp)**: for a quadratic objective + linear constraints, inject the Hessian 2W → skip the AD sweep, one Newton step.
- **Chunked broadcast (chunked-broadcast-geometry-queries)**: `signed_distance.py` solid angle and winding number in chunks of 5e5/1e6 elements.
- **mellowmax penalty**: smooth activation of inequality constraints.

## Anti-patterns
- Explicit inverse, exhaustive distance computation without a spatial data structure.

## Sources
- https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/core/parameterization/parameterization_solver.py
- https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/core/geometry/signed_distance.py
- https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/optimization/optimization.py
