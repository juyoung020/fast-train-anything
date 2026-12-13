# acados/acados

## Overview
Real-time NMPC C library (1.5k stars). The finished form of techniques for quickly solving small fixed-size structured problems.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None | README | Only in papers |

## Techniques
1. **RTI preparation/feedback separation**: `ocp_nlp/ocp_nlp_sqp_rti.c`.
2. **AS-RTI levels A~D**: same file.
3. **HPIPM Riccati**: `ocp_qp/ocp_qp_hpipm.c` BALANCE default.
4. **Partial condensing**: `ocp_qp/ocp_qp_partial_condensing.c`.
5. **CasADi+tera code generation**: `interfaces/acados_template/.../c_templates_tera`.
6. **GNSF/lifted IRK** — `acados/sim/`.
7. **Batch solver: outer parallel, inner thread 1**: `acados_ocp_batch_solver.py`, `-DACADOS_NUM_THREADS=1` recommendation (prevents oversubscription).
8. **Stage-parallel omp for nowait**: `ocp_nlp_common.c`.

## Verification and measurement
- Example tests, tic/toc per-stage timing statistics.

## Anti-patterns
- Nested inner and outer OpenMP (the documentation warns).

## Sources
- https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_nlp/ocp_nlp_sqp_rti.c
- https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_qp/ocp_qp_hpipm.c
- https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_qp/ocp_qp_partial_condensing.c
- https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/interfaces/acados_template/acados_template/acados_ocp_batch_solver.py
