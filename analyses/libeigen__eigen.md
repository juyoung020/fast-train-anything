# libeigen/eigen (gitlab)

## Overview
Header-only linear algebra. Large products use GotoBLAS-style GEBP: packing → block-panel microkernel. Small elementwise expressions are fused with expression templates.

## Speed claims
None (no official numbers in the repository).

## Techniques
### Cache-size-based blocks (`cache-size-tile-selection`)
`GeneralBlockPanelKernel.h` `evaluateProductBlockingSizesHeuristic`:
- kc: chosen so that lhs mr×kc + rhs kc×nr + result mr×nr fit in L1, as a multiple of k_peeling (8).
- Equalized while keeping the number of sweeps so the last block is not left small.
- On AVX-512, the `l1*=4` inflation overflows, so it is recomputed with 85 % of the real L1.
- nc: the larger of L2×1.5 or the per-core share of L3: sizing to the whole server L3 would push out other cores.

### Micro-step + dual accumulators (`register-blocked-microkernel`)
```cpp
auto* odd_acc = use_double_accum ? D : C;
EIGEN_GEBP_DO_STEP(0, C); EIGEN_GEBP_DO_STEP(1, odd_acc); ...
```

### Pinning registers with empty asm (`inline-asm-register-pin`)
```cpp
__asm__("" : "+x"(ACC[0]), ..., "+x"(ACC[7]));   // GCC SSE
__asm__("" : "+w,m"(A[0]), "+w,m"(A[1]), "+w,m"(A[2]));   // NEON
```
The code does nothing, but forces the compiler to keep the value in a register, eliminating spills. Conditional on compiler and version.

### Fixed prefetch distance (`software-prefetch-distance`)
`prefetch(blA + (MrPackets*KVAL + 16)*LhsProgress)`, and rhs too only on Arm/MIPS.

### Expression templates (`expression-template-lazy-eval`)
`CoreEvaluators.h`, `AssignEvaluator.h`. Products are temporarily eliminated with `noalias()`.

## Verification
`test/product_large.cpp` and so on.

## Anti-patterns
Excessive L1 inflation → recalibrated. Holding expressions with `auto` → dangling.

## Sources
- https://gitlab.com/libeigen/eigen/-/blob/4ac692e5408be98af64a5944f2ef45ad60d421f3/Eigen/src/Core/products/GeneralBlockPanelKernel.h
