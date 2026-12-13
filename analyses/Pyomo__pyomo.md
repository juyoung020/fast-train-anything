# Pyomo/pyomo

## Overview
A Python algebraic modeling language. Little direct relevance to training speedup, but the techniques for "processing Python expression trees quickly" and the performance-regression measurement method are worth referring to.

## Speed claims
None (examples/performance reproduces the JuMP paper's benchmark models).

## Techniques
1. **Self-registering type dispatch** (`pyomo/repn/util.py::BeforeChildDispatcher`): `__missing__` returns the registration function → only the first-seen type is inspected.
2. **Template-constrained source generation + exec** (`pyomo/repn/linear_template.py::_build_evaluator`): index loops and `linear_indices.append(...)` are generated as code and compiled once.
3. **APPSI persistent solver incremental update** (`pyomo/contrib/appsi/base.py::UpdateConfig`): only changes are applied, and fixed variables are treated as parameters so the constraint structure is invariant.
4. **Block triangularization** (`incidence_analysis/scc_solver.py`).
5. **Lazy identification of quadratic terms, quicksum** (documentation `performance.rst`).
6. **Significance-based performance comparison** (`scripts/performance/compare.py`): z=1.645 (95%), gc.collect twice, sha, diff and platform recorded.

## Verification and measurement
pytest matrix, `scripts/performance`, `HierarchicalTimer`.

## Anti-patterns
Nothing in particular.

## Sources
- https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/repn/util.py
- https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/repn/linear_template.py
- https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/contrib/appsi/base.py
- https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/contrib/incidence_analysis/scc_solver.py
- https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/scripts/performance/compare.py
