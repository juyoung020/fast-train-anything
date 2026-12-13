# the-dual-space/pymoo

## Overview
Evolutionary single- and multi-objective optimization (NSGA-II/III, MOEA/D, GA, DE, CMA-ES, PSO). Hotspots are Cython/C++ + Python fallbacks, with sorting and HV delegated to moocore. relevance: partial (evolution-strategy-based policy and HPO search).

## Speed claims
None (only `tests/benchmark/run_native_biobj.py` scripts).

## Techniques
1. **Dual registration of compiled and Python versions** (`pymoo/functions/__init__.py`): a table of function name → {python, cython}, and in `auto` mode the compiled version. A warnings message if absent.
2. **Cython checks off + libcpp vector** (`functions/compiled/non_dominated_sorting.pyx`).
3. **moocore delegation** (`util/nds/non_dominated_sorting.py`): when there are 255 objectives or fewer and the default dominator, `pareto_rank`, and HV also uses moocore.
4. **Two-objective sorting sweep** (`_fast_biobjective_nondominated_sort`): after lexsort, compare the minimum of the second objective. Estimate: O(N·K) for K fronts.
5. **Early stop of partial sorting**: `n_stop_if_ranked`.
6. **Skipping already-evaluated individuals** (`core/evaluator.py`).
7. **Population vector evaluation / runner** (`core/problem.py`, `docs/source/parallelization/*`): starmap, joblib, PyTorch/JAX GPU. JAX needs float64 on.
8. **Robust termination** (`termination/default.py`): xtol/ftol/cv over a period window.

## Use in training
When searching policies with ES/GA, evaluate the population as one batched environment run, skip re-evaluating surviving parents (considering noise), and do the Pareto computation natively.

## Sources
- https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/functions/__init__.py
- https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/functions/compiled/non_dominated_sorting.pyx
- https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/util/nds/non_dominated_sorting.py
- https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/functions/standard/non_dominated_sorting.py
- https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/core/evaluator.py
- https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/termination/default.py
