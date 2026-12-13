# OpenMDAO/Aviary

## Overview
NASA aircraft conceptual design and mission optimization (OpenMDAO + dymos collocation). The model-assembly layer for gradient-based (IPOPT/SNOPT) multidisciplinary optimization.

## Speed claims
None.

## Techniques
1. **Node-axis vectorization + diagonal partials** (`mission/energy_state/ode/range_rate.py`): `declare_partials(rows=arange, cols=arange)`.
2. **Full Jacobian coloring on by default** (`core/aviary_problem.py::add_driver`).
3. **Engine deck metamodel interpolation** (`subsystems/propulsion/engine_deck.py`, `utils/data_interpolator_builder.py`): structured/semi-structured grids, throttle normalization, idle extrapolation.
4. **Restart warm start** (`run_aviary_problem(restart_filename=...)`).

## Verification and measurement
`validation_cases/benchmark_tests/test_bench_*.py`: rtol 2e-3 against SNOPT reference values. `run_all_benchmarks.py` generates the BENCH results table (accuracy, not time).

## Anti-patterns
None (within the scope observed).

## Sources
- https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/mission/energy_state/ode/range_rate.py
- https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/core/aviary_problem.py
- https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/subsystems/propulsion/engine_deck.py
- https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/validation_cases/benchmark_tests/test_bench_GwGm.py
