# dietmarwo/SQP-craft

## Overview
An SQP nonlinear optimization solver written in Rust. What is worth seeing is the record of 30 performance iterations in `docs/performance-30/RESULTS.md`. With planning, measurement, auditing, and even disclosure of remaining regressions, it is a model of performance-work methodology.

## Speed claims
| Item | Value |
|---|---|
| Geometric mean of 4 main fixtures | 1.247× (orbit20 1.194, orbit40 1.118, separable128 1.204, restoration64 1.504) |
| 6 holdout sizes fixed before tuning | 1.15–1.45× |
| Repeated QP batch with the same Hessian | qp-box 34.2×, qp-zero 13.3×, qp-free-dense 5.9× |
| Remaining regressions | Clarabel orbit-20 230→244 ms, CSR kernel 4% slower |

## Techniques
- **bitwise-key-factor-reuse** (`crates/activeset/src/lib.rs::Work::load`)
  - The Cholesky factorization is reused only when the pattern and values of the Hessian are exactly identical under `to_bits`.
  - If even one differs, the cache is invalidated immediately.
  - The inverse before rotation is promoted to the cache only after reuse across calls is confirmed.
- **interleaved-ab-measurement**
  - Fixed to 1 CPU thread; after 1 warm-up, run 7 times in new processes and use the median.
  - The original and the final version are measured with the same harness.
  - A measurement that looked like a 12% regression was under 1% when re-measured with 9 repetitions.
- **frozen-holdout-sizes**: 6 holdout sizes were fixed before tuning.
- **large-paired-result-audit**
  - 17,372 pairs were compared. The maximum objective difference was 0.0, and the outer iteration counts did not change.
  - However, the direct QP path has a review flag because the last bit changed on CUTEst problems.
- **thread-oversubscription-guard** (`crates/sqp/src/batch.rs::try_solve_many`)
  - Outer workers × inner threads is limited to 8 or fewer.
  - Dedicated threads are used instead of a thread pool, because with a pool another task starts on the same stack when an inner kernel blocks.
- **tiled-inverse-bit-identical** (`dense.rs::inverse_panels`): blocking by panel keeps the operation order, so the result is bit-identical.
- **preflight-memory-budget** (`partitioned.rs`): checks memory with `check_memory` and first computes the symbolic factorization nnz within the fill budget.

## Verification and measurement
- There is an independent KKT check (`crates/core/src/kkt.rs`).
- There are bit-preservation tests.
- Raw samples and hashes are kept.

## Anti-patterns
None. On the contrary, it does not hide regressions. It states itself that the default Clarabel backend gets no improvement.

## Use in training
A procedure to take and use as is when optimizing training speed.
- Measurement: fixed threads, new process, median
- Overfitting check: holdout settings
- Result check: verify result identity with a large paired audit
- Reuse: cache keyed by bits
- Parallelization: limit the nested thread budget

## Sources
- https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/docs/performance-30/RESULTS.md
- https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/activeset/src/lib.rs
- https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/sqp/src/batch.rs
- https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/activeset/src/dense.rs
- https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/sqp/src/partitioned.rs
