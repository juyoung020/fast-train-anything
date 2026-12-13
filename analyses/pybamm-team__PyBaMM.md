# pybamm-team/PyBaMM

## Overview
A physics-based battery model (SPM, SPMe, DFN) framework. Symbolic expression tree → discretization (finite volume) → backend (CasADi / JAX / **Rust core**) → solver (IDAKLU = SUNDIALS IDA + KLU, diffsol, JAX BDF). Recently `packages/pybamm-rust` came in as an expression compiler taking over the role of CasADi (`model.convert_to_format = "rust"`).

## Speed claims
No numbers in the README.

## Techniques
1. **Expression DAG → flat tape** (`pybamm-core/src/lib.rs`, `ir/mod.rs`, `arena.rs`): arena allocation (shared subexpressions) → simplify/zero_propagate/CSE/DCE → fixed-size instructions + a single scratch buffer + a constant pool.
2. **Colored Jacobian** (`coloring.rs`) + **constant-element folding** (`const_entries.rs`).
3. **Forward/reverse selection** (`tangent.rs`, `adjoint.rs`, `row_extract.rs`).
4. **Bit-identical lane batching** (`eval_batch.rs`, `tangent_batch.rs`): K lanes, accumulation order preserved → bit-identical. The lane width is from a cost model (constants based on M4).
5. **Parallel input sets** (`solver/batch.rs`): rayon fan-out, bit-identical with serial. IDAKLU also `num_threads/num_solvers`.
6. **Scratch pool** (`pybamm-python/src/scratch_pool.rs`): allocation-free concurrent calls after releasing the GIL.
7. **Per-device placement of the JAX solver** (`jax_solver.py`): asyncio on CPU, vmap on GPU, a per-model compile cache.
8. **Output-variable subset / store only first and last** (`idaklu_solver.py`).

Use in training: write the environment dynamics and rewards as symbolic expressions and lower them to flat tapes and kernels, but keep a bit-comparison test against the original.

## Verification and measurement
- `tests/test_residual_bit_exactness.rs`: bit-identical before and after simplification.
- proptest: rewrite semantics, batched evaluation, soundness of the sparsity pattern, tangent versus finite difference (regression seeds kept).
- Benchmarks: pytest-benchmark `--benchmark-compare-fail=mean:125%`, memray peak (fresh interpreter), scaling exponent p (time ~ size^p), number of imported modules → Bencher. The PR workflow filters by path and then runs in a Docker image.

## Anti-patterns
Nothing special. However, `zero_propagate` can replace NaN points with 0 (stated in the documentation).

## Sources
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/README.md
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/lib.rs
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/eval_batch.rs
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/tangent_batch.rs
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/solver/batch.rs
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/tests/test_residual_bit_exactness.rs
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/src/pybamm/solvers/idaklu_solver.py
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/src/pybamm/solvers/jax_solver.py
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/tests/benchmarks/README.md
