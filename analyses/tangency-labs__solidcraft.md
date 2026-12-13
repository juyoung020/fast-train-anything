# tangency-labs/solidcraft

## Overview
A parametric CAD made in Rust. From the speedup viewpoint, what is useful is the two caches and the oracle verification.

## Speed claims
No numeric claims. Only a qualitative remark "repeats were most of the time" in the `lm_memo.rs` comment.

## Techniques
- **scoped-bitexact-run-memo** (`crates/sketch/src/lm_memo.rs`)
  - Problem: if an edit cannot be solved in one go, use continuation, and if that fails too, split into 2, 4, 8, 16 steps and solve again. Every attempt starts from the same state, so the preceding sub-runs were repeated as they were, and this repetition took most of the time.
  - Solution: hash all the inputs read by an LM run bit by bit and remember the result.
  - The cache is thread_local with at most 512 entries. A Drop guard clears the cache when the scope ends (including on panic).
- **persisted-per-stage-state-cache** (`crates/doc/src/model_cache.rs`)
  - Per-feature results are stored in the design file, so files are not re-evaluated on opening.
  - Shared bodies are stored only once. If space is short, part of the state is thinned out (`thinned`), and only that part is re-evaluated on opening.
- **independent-oracle-tests** (`docs/oracle.md`)
  - 90/90 pass. The reference values are 69 analytic solutions and 21 from FreeCAD.
  - The compared items are volume, area, center of gravity, bbox and Hausdorff distance.

## Verification and measurement
Compare against the oracle, and verify by exporting to STEP and reading it back.

## Use in training
In routines that retry with more steps (curriculum, continuation), remove repeated sub-computations with a bit-keyed memo.

## Sources
- https://github.com/tangency-labs/solidcraft/blob/b019c2ef179c69ed240353e31017f489f26e9f9c/crates/sketch/src/lm_memo.rs
- https://github.com/tangency-labs/solidcraft/blob/b019c2ef179c69ed240353e31017f489f26e9f9c/crates/doc/src/model_cache.rs
- https://github.com/tangency-labs/solidcraft/blob/b019c2ef179c69ed240353e31017f489f26e9f9c/docs/oracle.md
