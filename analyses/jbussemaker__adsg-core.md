# jbussemaker/adsg-core analysis

## Overview
DLR's Design Space Graph (DSG) library. Models a hierarchical architecture design space made of choice, connection and additional design variables as a directed graph and turns it into an optimization problem (design vector → architecture → evaluation). The optimization algorithm itself is left to SBArchOpt. relevance: partial (the "problem encoding" side of mathematical optimization).

## Speed claims
| Claim | Source |
|---|---|
| No published numbers | - |

## Techniques
### 1. Automatic encoder selection within a time limit (encoder-auto-selection-timeboxed)
- Bottleneck: depending on the encoding of connection choices (an assignment problem), the design-vector size and waste ratio differ greatly, and some encodings are exponentially expensive just to build.
- Implementation: `selector.py` `EncoderSelector._get_best_assignment_manager`: pattern encoder → (if the number of matrices ≤ 1e3) all eager + lazy → otherwise lazy only. For each candidate `run_timeout(0.25 s)`, discarded on Timeout/MemoryError. Terminates immediately if the imputation ratio is 1 and distance correlation ≥ 0.95.
- Pitfalls: thread termination is asynchronous exception injection, so it stops late inside C code.
- Use in training: automatically score and select action-space encoding candidates within a time limit.

### 2. Scoring encodings by imputation ratio (imputation-ratio-encoding-metric)
- Number of design-vector combinations / number of actual valid architectures. If large, the optimizer evaluates the same thing repeatedly. Large values are stopped early with `Encoder.with_early_detect_high_imp_ratio`.

### 3. numba njit (parallel) + warm-up (numba-jit-enumeration)
- `matrix.py` `_validate_matrix`, `yield_matrices`, `_branch_matrices` (parallel=True). `initialize_numba` compiles first with a 2×2 problem so that compilation time does not mix into the time-limit judgment.

### 4. Configuration-hash disk cache (persistent-disk-result-cache)
- `MatrixGenSettings.get_cache_key`: src/tgt/exclusion/existence pattern + cache_version → md5. Pickle to `user_cache_dir('ADSG')`. `func_cache.cached_function` stores in the object's __dict__ with a pickle+md5 key (serializable) + lru_cache.

### 5. Separate fast and complete analyzers (fast-vs-complete-analyzer)
- `FastHierarchyAnalyzer` ignores most interactions, and the combination count is the upper bound of the Cartesian product.

## Verification and measurement
- pytest, GitHub Actions (ubuntu/windows, 3.10/3.12), slow tests in a separate workflow. No performance benchmarks.

## Anti-patterns
- A case where JIT time mixing into time-based selection was solved with a warm-up.

## Sources
- https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/selector.py
- https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/time_limiter.py
- https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/matrix.py
- https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/func_cache.py
- https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/hierarchy/fast.py
