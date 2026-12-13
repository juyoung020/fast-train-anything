# idaholab/moose

## Overview
INL's multiphysics FEM framework. For speedup, look at three places.
- The new Kokkos GPU backend
- MultiApp fixed-point iteration acceleration
- PerfGraph instrumentation

## Speed claims
There are no numeric performance claims in the range surveyed.

## Techniques
- **host-type-erasure-device-static-dispatch** (`KokkosDispatcher.h`)
  - The virtual function `parallelFor` of `DispatcherBase` is called only on the host.
  - The device-side functor is called statically with a concrete type, so there are no virtual calls inside the GPU.
- **flattened-multidim-thread-index** (`KokkosThread.h`)
  - A 1D thread id is converted into a multidimensional index with `(tid / _strides[dim]) % _dims[dim]`.
- **atomic-scatter-residual-assembly** (`KokkosResidualObject.h`)
  - Elementwise residuals and matrix contributions are accumulated into global vectors and matrices with `Kokkos::atomic_add`.
  - Pitfall: atomic contention.
- **secant-steffensen-fixed-point-acceleration**
  - `SecantSolve.C` and `SteffensenSolve.C` accelerate Picard iteration with the previous two iterates (`xn_m1`, `fxn_m1` tags).
- **live-scoped-perf-graph**
  - `PerfGraph.C` has a live-output feature. The default threshold is 5 s.

## Verification and measurement
TestHarness compares against gold exodiff.

## Use in training
- When moving several modules to the GPU, avoid device virtual calls.
- Flatten multi-axis work before launching.
- Accelerate fixed-point iteration in coupled simulation with Secant.

## Sources
- https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/include/kokkos/base/KokkosDispatcher.h
- https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/include/kokkos/base/KokkosThread.h
- https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/include/kokkos/base/KokkosResidualObject.h
- https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/src/executioners/SecantSolve.C
- https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/src/utils/PerfGraph.C
