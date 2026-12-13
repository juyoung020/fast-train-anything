# mlau154/pymead

## Overview
An airfoil parameterization GUI + genetic-algorithm shape optimization (evaluation is external XFOIL/MSES). The scheduling that saves evaluation budget is useful, so partial.

## Speed claims
None.

## Techniques
1. **Cheap validity pre-check** (`pymead/optimization/pop_chrom.py::Chromosome.chk_*`): skip CFD if geometric constraints fail.
2. **Launch generously and stop when the population is full** (`Population.eval_pop_fitness`): imap_unordered, terminate the pool and child processes when population_size is reached.
3. **Per-generation checkpoint resume** (`shape_optimization.py::write_alg_data/read_alg_data`).

## Verification and measurement
pytest. No benchmarks.

## Anti-patterns
O(N^2) rearrangement when reflecting results, worker prints everywhere.

## Sources
- https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/optimization/pop_chrom.py
- https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/utils/pymead_mp.py
- https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/optimization/shape_optimization.py
