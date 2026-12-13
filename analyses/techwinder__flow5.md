# techwinder/flow5

- Commit `66031cf7`, C++/Qt, GPL-3.0, 258 stars. xflr5 v7: 3D panel method, VLM, LLT.
- relevance: partial: superposition of unit solutions for linear aerodynamics, precision switching, block threads.

## Speed claims
None.

## Techniques
### 1. Unit right-hand-side superposition (`unit-rhs-superposition`, `factor-apply-split`)
```cpp
RHS[i]  = VInf.x  * m_uRHS[i] + VInf.y *m_vRHS[i] + VInf.z *m_wRHS[i];
RHS[i] += Omega.x * m_pRHS[i] + Omega.y*m_qRHS[i] + Omega.z*m_rRHS[i];
```
- `PlaneTask::loop` does `LUfactorize` once, and then only back-substitution/combination in the angle-of-attack loop.

### 2. Matrix precision switching (`switchable-matrix-precision`)
- `s_bDoublePrecision` → `m_aijd` (dgetrf) or `m_aijf` (sgetrf). For FP32 the right-hand side is copied to float and restored (no iterative refinement).

### 3. Block threads (`block-thread-split`)
- `makeUnitRHSVectors`, `makeRHS`, `makeWakeContribution`: `std::thread` per block, join, partial sums. The BLAS thread count is set separately.

### 4. Mirror evaluation (`symmetry-in-kernel`)
- Ground effect: mirrored evaluation points instead of symmetric panels.

## Verification
- GUI test dialog (`flow5-app/test/tests/*`). No automatic CI numerical tests.

## Anti-patterns
- Threads are created and joined on every call.

## Sources
- https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/panelanalysis.cpp
- https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/p3analysis.cpp
- https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/planetask.cpp
- https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/api/panelprecision.h
