# stack-of-tasks/pinocchio

commit `eed988227087a876e9c4a1af008e0fd5720a1093` · BSD-2 · C++ (Eigen, coal) · relevance: core

## Overview
A C++ template library implementing rigid multibody dynamics (RNEA, ABA, CRBA, contact and impulse dynamics) and their analytic derivatives. It is the dynamics foundation of trajectory-optimization libraries such as crocoddyl and aligator. Speed comes from (1) compile-time dispatch of joint types, (2) kinematic-tree sparsity, (3) analytic derivatives, (4) CppADCodeGen code generation, (5) an OpenMP batch pool, (6) convergence acceleration of the ADMM contact solve.

## Speed claims
| Source | Condition | Value |
|---|---|---|
| README.md "Performances" | i7 2.4 GHz laptop, several robots | Figures only (doc/images/pinocchio-performances.png), no table |
| README.md | Code generation | See the external paper hal-01866228 |

## Techniques

### 1. Compile-time dispatch of joint types (compile-time-branching)
- Bottleneck: per-joint type branches and virtual calls.
- Location: `include/pinocchio/src/algorithm/aba.hxx` `AbaWorldConventionForwardStep1` inherits `fusion::JointUnaryVisitorBase`, and `algo<JointModel>` is instantiated per joint type.
```cpp
template<typename JointModel>
static void algo(const JointModelBase<JointModel> & jmodel, JointDataBase<...> & jdata, ...)
{ jmodel.calc(jdata.derived(), q.derived(), v.derived()); ... }
```
- Effect: each joint's calc and motion subspace S are unrolled into fixed-size Eigen blocks (README "unroll most of the computations directly at compile time").
- Use in training: move the per-entity-type branching in a simulation step to template/static arguments.

### 2. Kinematic-tree sparsity (kinematic-tree-sparsity, new technique)
- Location: `include/pinocchio/src/algorithm/cholesky.hxx` traverses only the ancestor chain with `nvSubtree_fromRow`, `parents_fromRow`.
```cpp
for (int j = model.nv - 1; j >= 0; --j) {
  const int NVT = data.nvSubtree_fromRow[(size_t)j] - 1;
  for (int _i = data.parents_fromRow[(size_t)j]; _i >= 0; _i = data.parents_fromRow[(size_t)_i])
```
- Effect: cost proportional to the tree depth instead of a dense Cholesky. The inverse-matrix product (Minv) has the same structure.

### 3. Analytic derivatives (analytical-rbd-derivatives, new technique)
- `aba-derivatives.hpp`, `rnea-derivatives.hpp`, `rnea-second-order-derivatives.hpp`, `constrained-dynamics-derivatives.hpp`. Stores intermediate values for the derivatives during the forward pass (`data.oh[i] = data.oYcrb[i] * ov; // necessary for ABA derivatives`).
- Use in training: for differentiable simulation, iLQR/DDP and model-based RL Jacobians, use analytic expressions instead of finite differences.

### 4. AD tape → C code generation → compiled library (ad-tape-codegen-compiled-lib, new technique)
- Location: `include/pinocchio/src/codegen/cppadcg/algorithm/code-generator-base.hxx` `compileLib(gcc, "-Ofast")`, `existLib`, `loadLib`; `benchmark/timings-cppad-jit.cpp` compares CppAD JIT (toJIT) with CppADCodeGen (toBIN).
- Pitfall: since `-Ofast` is the default, it may not be bit-identical to the reference. An existing library is reused, so beware of cache invalidation when the model changes (estimated).

### 5. Per-thread Model/Data pools + OpenMP (per-thread-model-data-pool, new technique)
- Location: `include/pinocchio/src/algorithm/parallel/aba.hxx` `abaInParallel`, `rneaInParallel`; collisions also `collision/parallel/`.
```cpp
#pragma omp parallel for schedule(static) // same computational cost for all threads
for (i = 0; i < batch_size; i++) {
  Data & data = datas[(size_t)omp_get_thread_num()];
  res.col(i) = aba(model, data, q.col(i), v.col(i), tau.col(i), Convention::WORLD); }
```
- Use in training: in CPU vectorized environments, preallocate thread-local workspaces and split the batch by columns.

### 6. ADMM contact-solve convergence acceleration (anderson-acceleration, adaptive-penalty-update, solver-warm-start: new techniques)
- Location: `include/pinocchio/src/algorithm/solvers/admm-solver.hxx`.
  - Anderson acceleration: `anderson_history.fit(); getAcceleratedIterates(...)`; if primal feasibility gets worse, clear the history and use the pre-acceleration iterate.
  - rho update rules: spectral (the largest and smallest Delassus eigenvalues, computed with Lanczos), OSQP-style, linear. The refactorization frequency is limited with `rho_min_update_frequency`.
  - Warm start: the previous solution in the result struct, with the eigenvalue estimates `has_value()` cached.
- Use in training: if most of the step time of a contact-heavy RL environment is the iterative solve, cut the iteration count with acceleration, warm start and adaptive penalties.

### 7. Measurement hygiene (pin-threads-same-core-type, new technique)
- `benchmark/README.md`: on CPUs mixing P/E cores, only on the same core type, one thread per core. google benchmark `--benchmark_repetitions`.

## Verification and measurement method
- `unittest/finite-differences.cpp`: analytic derivatives vs finite differences.
- `unittest/parallel-aba.cpp`: parallel vs sequential.
- `unittest/cppadcg/*.cpp`: generated code vs the original algorithm.
- Tracy profile zones (`PINOCCHIO_TRACY_ZONE_SCOPED_N`) are embedded in the solver.

## Anti-patterns
- Measuring in parallel on a hybrid CPU without pinning threads gives wrong results (the README itself warns).

## Sources
- https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/aba.hxx
- https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/cholesky.hxx
- https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/parallel/aba.hxx
- https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/solvers/admm-solver.hxx
- https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/codegen/cppadcg/algorithm/code-generator-base.hxx
- https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/benchmark/README.md
- https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/benchmark/timings-cppad-jit.cpp
