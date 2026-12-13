# YudoTLE/openballistics

- Commit `c317f62a`, header-only C++17 + pybind11, MIT, 20 stars. Ballistic trajectories and firing solutions (STANAG 4355, McCoy).
- relevance: partial: single-trajectory CPU solve. A pattern usable for computing firing solutions for rewards and expert policies.

## Speed claims
None (only the phrase "high-performance", no benchmarks).

## Techniques
### 1. RK45 FSAL + dense output (`embedded-rk-fsal-dense`)
```cpp
if (err <= 1.0) { t += dt; std::swap(x, xnew); std::swap(k1, k7); k1_valid = true; }
dt = next_dt(dt, err, dtmax); // clamp(0.9*err^-0.2, 0.1, 5)
```
- `integrators/rk45.hpp`. Step buffers k1~k7 are allocated once outside the loop.

### 2. Brent on dense output (`dense-output-root-search`)
- Flight-time optimization in `ballistics.hpp`: miss distance per step interval in the `integrate_dense` callback, `brent_find_minima(interpolate(z,t))` in the minimal interval, with no re-integration.

### 3. Vacuum analytic initial guess + LM (`analytic-initial-guess`)
- `optimize_launch_direction_impl`: azimuth and elevation initial values from the displacement considering gravity only, `Eigen::LevenbergMarquardt<NumericalDiff>` (eps 1e-7, factor π·0.1).

### 4. Chunked lazy trilinear field (`lazy-chunked-field-cache`)
- `interpolators/lazy_trilinear.hpp`: 16³ chunks, evaluation tracked by a bitset, 1/2/4/8 chunk branches when straddling a boundary.

### 5. YAML specification code generation (`codegen-from-model`)
- `codegen/` → `api/ballistics.hpp`, `python/src/bindings.cpp`.

## Verification
- CI build only. No tests against analytic solutions or references.

## Anti-patterns
- No measurement behind the performance claims. The lazy cache is mutable state inside a const method (not thread-safe, estimated).

## Sources
- https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/integrators/rk45.hpp
- https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/ballistics.hpp
- https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/interpolators/lazy_trilinear.hpp
- https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/math/minimizer.hpp
- https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/codegen/__main__.py
