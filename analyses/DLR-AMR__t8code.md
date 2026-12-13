# DLR-AMR/t8code analysis

## Overview
C/C++ library for adaptive mesh refinement (AMR) management on a forest of trees. Mixes line, quad/hex (p4est Morton), triangle/tetrahedron (TM curve), prism and pyramid. MPI-distributed, with refinement, coarsening, 2:1 balance, weighted partitioning, ghosts and search. commit 4d2175a.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| Scales to 1 million MPI ranks and 1 trillion elements | README.md | No measurement in the repository |
| Several orders of magnitude speedup over a uniform fine mesh | README.md | Qualitative |

## Techniques
1. **Adaptive mesh**: `t8_forest_adapt.cxx`: refinement/coarsening by user callback, recursive family-wise coarsening with `t8_forest_adapt_coarsen_recursive`. Compute only in regions of interest.
2. **Space-filling-curve linear id**: `t8_standalone_implementation.hxx` `element_get_linear_id`: climbing to ancestors and adding the leaf counts of preceding siblings gives the SFC position. The element array is stored in SFC order, and partitioning into contiguous ranges means minimal communication and cache locality.
3. **Weighted prefix-sum partitioning**: `t8_forest_partition.cxx` `t8_forest_partition_compute_new_offset`: local weight sum → previous-rank sum via `MPI_Exscan` → Bcast of the total → scan the elements and record an offset each time `forest_weight*iproc/mpisize` boundary is crossed (a while loop to handle empty partitions). Without weights, `floor(N*i/P)`.
4. **Shared-memory offset array**: `t8_shmem_array_*`: ranks within a node share the partition table.
5. **Templated element scheme + memory pool**: `t8_standalone_scheme<TEclass>`, `if constexpr`, `sc_mempool`.
6. **Built-in profiling**: `forest->profile->*_runtime` and `sc_stats` of `benchmarks/t8_time_*.cxx`.

## Use in training
- Method 3 (cost prefix-sum boundaries) when splitting environments with different costs across multiple GPUs.
- Morton-sorting of agents and particles for neighbor-search locality.

## Verification and measurement
gtest suite + codecov, debug-build invariants (`t8_forest_partition_test_desc` checks SFC order across rank boundaries). Benchmarks use repetitions + per-rank statistics.

## Anti-patterns
- The linear id computation, generalized to allow swappable SFCs, is an iterative loop (slower than bit-operation-only code, estimated).

## Sources
- https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_forest/t8_forest_partition.cxx
- https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_forest/t8_forest_adapt.cxx
- https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_schemes/t8_standalone/t8_standalone_implementation.hxx
- https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/benchmarks/t8_time_fractal.cxx
