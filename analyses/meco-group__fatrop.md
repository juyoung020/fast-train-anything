# meco-group/fatrop

## Overview
An interior-point NLP solver for optimal control (C++). Ipopt-style filter line search, restoration phase and monotone barrier update + a linear solver specialized to the OCP structure. Recently the dense (IK, PnP) and graph (SLAM, BA) NLP interfaces were extended to reuse the same IP algorithm. A WebAssembly demo exists.

## Speed claims
No numbers (only "fast").

## Techniques
1. **Generalized Riccati recursion** (`src/ocp/aug_system_solver.cpp`): in reverse order of stage k, SUBSDYN (accumulate the Hessian with `gemm_nt`+`syrk_ln_mn`) → TRANSFORM (rank decomposition of equalities with `lu_fact_transposed`, remaining equalities pass to the next stage) → SCHUR (`potrf_l_mn` Cholesky, pivot check). Linear in K.
2. **BLASFEO small kernels + row fusion**: one gradient row is appended to the matrix (nu+nx+1) so vector operations are absorbed into matrix operations.
3. **Block AMD elimination order** (`src/graph/elimination_order.cpp`): weighted by block size, quotient graph.
4. **MPC shifting warm start** (`examples/ocp/quadrotor_mpc_example.cpp`): the previous solution is pulled forward one stage and `set_warm_xk/uk`. Comment: "a handful of iterations".
5. **fatropgen**: CasADi → C/C++ generation and compilation → `.so` dlopen.
6. **Template static dispatch**: `IpAlgorithm<ProblemType>`.

Use in training: when putting an MPC teacher or safety filter into rollouts, the Riccati structure + warm start are the key.

## Verification and measurement
- `unittest/dense/dense_vs_ocp_regression_test.cpp`: comparison of the iteration order (mu, primal and dual) between dense and OCP.
- Per-stage timers (`ip_timings.hpp`).

## Anti-patterns
- An unnecessary `gecp` copy that a comment admits to (SYRK feature not implemented).

## Sources
- https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/src/ocp/aug_system_solver.cpp
- https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/src/graph/elimination_order.cpp
- https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/examples/ocp/quadrotor_mpc_example.cpp
- https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/unittest/dense/dense_vs_ocp_regression_test.cpp
- https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/fatropgen/README.md
