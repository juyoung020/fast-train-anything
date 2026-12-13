# mdolab/openconcept analysis (relevance: partial)

## Overview
MDAO (OpenMDAO) for conceptual design of electric, hybrid and hydrogen aircraft. Commit `6351bf4`. README: "the reason for efficiency is the analytic derivatives built into every routine" (no numbers).

## Techniques
1. **Analytic and sparse partial derivatives**: `compute_partials` + sparse declarations per component. Lowers the cost of Newton solves and gradient-based optimization.
2. **Time-vectorized trajectory** `utilities/math/integrals.py::simpson_cache_matrix/bdf3_cache_matrix`: cumulative integration is made a constant sparse matrix (`tri_mat`), computing all mission nodes at once. `Integrator(num_nodes=nn, method="simpson")` from `mission/phases.py`.
3. **Smooth joining of piecewise models** `atmospherics/atmospherics_data.py`: a cubic polynomial between troposphere and stratosphere, branches removed by mask multiplication.

## Use in training
Writing trajectory and system-identification problems with integration matrices instead of a time loop makes batching and differentiation simple. The masks and polynomial blending of the atmosphere model carry over to a GPU kernel as is.

## Sources
- https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/utilities/math/integrals.py
- https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/atmospherics/atmospherics_data.py
- https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/mission/phases.py
