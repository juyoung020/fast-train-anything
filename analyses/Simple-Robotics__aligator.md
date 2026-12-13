# Simple-Robotics/aligator

commit `124457545837ca2e7647a88e4e238bd7c11abc5f` · BSD-2 · C++ · relevance: core

## Overview
Constrained trajectory optimization library. ProxDDP (proximal augmented-Lagrangian DDP) and FDDP. The linearized LQ subproblems are solved by the `gar/` module (proximal Riccati, dense Riccati, time-parallel Riccati). Dynamics based on pinocchio.

## Speed claims
No numbers in the repository. The README points to the aligator-bench repository (comparison with ALTRO and Ipopt) and the RSS 2024 paper.

## Techniques
### 1. Proximal Riccati recursion (riccati-structure)
`include/aligator/gar/proximal-riccati.hxx`, `riccati-kernel.hxx` `backwardImpl`. Equality constraints are regularized with the proximal term mueq so that the blocks are always invertible.

### 2. Time-parallel condensing (time-parallel-condensing)
`include/aligator/gar/parallel-solver.hxx`:
```cpp
constexpr workrange_t get_work(uint horz, uint thread_id, uint num_threads) {
  uint start = thread_id * (horz + 1) / num_threads; ...}
#pragma omp parallel num_threads(numThreads_)
{ ... Kernel::backwardImpl(stview, mueq, dtview); }
symmetricBlockTridiagSolve<ArMat>(sub, diag, super, kkt_sol_view, ldlt);
```
Each thread condenses its interval into a value function → the block tridiagonal system of interval-boundary variables is solved at once with LDL → parallel forward pass. To enable: `rollout_type=LINEAR`, `linear_solver_choice=PARALLEL`, `setNumThreads`.

### 3. Block tridiagonal iterative refinement (block-tridiag-iterative-refinement, new technique)
Same file: residual `blockTridiagMatMul` → finish if the infinity norm ≤ `condensedThreshold`, otherwise correct with the existing factorization `blockTridiagRefinementStep`.

### 4. Arena allocation + no-malloc zone (arena-allocator-no-malloc-hotpath, new technique)
`ArenaMatrix` (Eigen::Map over a polymorphic allocator), `mimalloc_resource`, `ALIGATOR_NOMALLOC_SCOPED` on the first line of forward/backward. `tests/nomalloc.cpp` checks the macro behavior. The benchmark also compares with and without the allocator (alloc argument).

### 5. BCL tolerance and penalty schedule (bcl-tolerance-schedule, new technique)
`solver-proxddp.hxx` `run`: on primal feasibility success the tolerance is tightened, on failure the penalty μ is reduced, and it is reinitialized when the lower bound is reached.

### 6. Nonmonotone line search and filter (nonmonotone-linesearch, new technique)
`linesearch-nonmonotone.hpp` Armijo with a moving-average criterion, `filter.txx`.

### 7. MPC warm start (solver-warm-start)
`utils/mpc-util.hpp` `rotate_vec_left`, `TrajOptProblem::replaceStageCircular`.

### 8. Thread placement (pin-threads-same-core-type)
`doc/advanced-user-guide.md`: `OMP_PLACES="cores(n)"`, `OMP_DISPLAY_AFFINITY`, use only P-cores.

## Verification and measurement
- `tests/gar/parallel.cpp`: the parallel solution's KKT residual ≤ EPS/TOL, comparison with a reference solution.
- `bench/gar-riccati.cpp`: nx=36, nu=12, N=2^e, serial/dense/parallel 2, 3, 4, 6 threads × with and without allocator. Tracy zones built in.

## Anti-patterns
- Parallel condensing is a loss for short horizons.

## Sources
- https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/gar/parallel-solver.hxx
- https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/solvers/proxddp/solver-proxddp.hxx
- https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/core/arena-matrix.hpp
- https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/tests/nomalloc.cpp
- https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/doc/advanced-user-guide.md
- https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/bench/gar-riccati.cpp
