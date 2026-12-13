# sandialabs/oso-airfoils

## Overview
A wind-turbine airfoil design GA script + results repository (mostly data). Swapping the evaluator (xfoil↔neuralfoil), MPI population parallelism, and NSGA-II diversity correction are the whole of the techniques.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| neuralfoil notebook version 24–48 hours, xfoil needs 128+ cores | runfiles/README.md | N_k=8, N_pop=200 |

## Techniques
1. **Swapping the surrogate evaluator**: `runfiles/neuralfoil_wrapper_noprint.py`.
2. **MPI round-robin evaluation**: `runfiles/ga_new_generation_mpi_nsga2_v2.py::newGeneration` (`i % size == rank`, gather/bcast).
3. **NSGA-II deduplication and a first-front cap**: the same file, with an analysis of the cause of collapse in the docstring.

## Verification and measurement
- About `mpi_wt_objective_test.py`.

## Anti-patterns
- Static assignment + variation in evaluation time → waiting. File duplication, data committed.

## Sources
- https://github.com/sandialabs/oso-airfoils/blob/e13e09db489caeaeabb33d84bd58042de5fea63f/runfiles/ga_new_generation_mpi_nsga2_v2.py
- https://github.com/sandialabs/oso-airfoils/blob/e13e09db489caeaeabb33d84bd58042de5fea63f/runfiles/README.md
