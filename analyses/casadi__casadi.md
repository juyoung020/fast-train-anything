# casadi/casadi

## Overview
A symbolic AD + nonlinear optimization framework. The runtime core is compilation of the SX expression graph (instruction sequence and work-array allocation), code generation, map parallelism and sparse Jacobians.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None (no numeric claims) | - | Only the "work array is N instead of M" message with verbose |

## Techniques
1. **Lifetime-based work-array reuse**: `SXFunction::init` refcount + LIFO stack.
2. **Flat instruction-sequence evaluation**: `SXFunction::eval`.
3. **CSE**: `cse` option.
4. **C code generation**: `code_generator.cpp`.
5. **Skipping CALL input copies**: `init_copy_elision`.
6. **Map parallelism (per-replica workspace partitioning, memory pre-checkout)**: `map.cpp` OmpMap/ThreadMap. Lock-free batch evaluation.
7. **Bit-vector sparsity propagation**: `get_jac_sparsity_gen`.
8. **Graph-coloring Jacobian compression**: `uni_coloring/star_coloring`, ad_weight.

## Verification and measurement
- test/ unit tests. Performance benchmarks could not be confirmed.

## Anti-patterns
- The parallel map warns and falls back to serial without the build option.

## Sources
- https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sx_function.cpp
- https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/map.cpp
- https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/function_internal.cpp
- https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sparsity_internal.cpp
- https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/code_generator.cpp
