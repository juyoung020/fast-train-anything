# the-dual-space/pysampling

## Overview
DoE sample generation (random, lhs, halton, sobol, riesz) and discrepancy and minimum-distance metrics. Pure NumPy. relevance: partial (design of HPO and initial-condition pools).

## Speed claims
None.

## Techniques
1. **Incremental distance update** (`src/pysampling/algorithms/lhs.py::maximin_swap`): swapping column j changes only the j coordinates of two points, so subtract and add only that coordinate's contribution from the cached squared distances, in O(n). The D2 row/column is committed only on acceptance. Training: incremental update of multi-entity pairwise-distance rewards.
2. **Energy + gradient at once** (`riesz.py::riesz_energy_and_grad`): sqrt removed using squared distances, diagonal = inf removes the self-pair branch.
3. **XOR cumulative scan** (`sobol.py`): the sequential recurrence `_X[i]=_X[i-1]^V[C[i-1]]` in one line with `np.bitwise_xor.accumulate`.
4. **Static table memoization** (`parse_file` + `@cache`): removes re-parsing of ~1000 rows per instance.
5. **Stagnation-based termination**: Adam with normalized gradients has a constant step size, so a step-based criterion never triggers → energy patience.
6. **maximin LHS + avoiding existing points**: puts Xp in the energy for sequential incremental design.

## Verification
Golden JSON (a fixed-seed point set), riesz only for determinism, Sobol comparison with a reference sequence.

## Anti-patterns
Comparing iterative-optimization outputs with golden fixed values breaks on every numpy build.

## Sources
- https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/lhs.py
- https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/riesz.py
- https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/sobol.py
- https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/tests/test_golden.py
