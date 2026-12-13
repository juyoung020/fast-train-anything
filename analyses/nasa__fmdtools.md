# nasa/fmdtools

## Overview
System-resilience (failure model) simulation. Runs failure and parameter-sample scenarios repeatedly in discrete time. The computation itself is pure Python, so relevance is partial: the structure that cuts down scenario-bundle execution is useful.

## Speed claims
None.

## Techniques
1. **Nominal snapshot branching (staged)** (`sim/propagate.py::MultiEventSimulation.run_nom/gen_inputs`): during one nominal run, a model copy is taken at each failure time → the failure scenario runs from that time. Removes the duplication of the common prefix interval.
2. **Pool.imap scenario parallelism** (`MultiSimulation.pool_runner`).
3. **Shrinking the history with track** (`analyze/history.py::History.init_att`).
4. **Memory pre-check** (`check_hist_memory/check_mdl_memory`): fail immediately if bytes x number of scenarios > max_mem.

## Verification and measurement
staged/non-staged result-identity doctest, pytest per example. No benchmarks.

## Anti-patterns
The model copy + the whole nominal history are pickled and sent to pool workers for every scenario (estimated: a serialization bottleneck for large histories).

## Sources
- https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/sim/propagate.py
- https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/analyze/history.py
- https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/define/container/base.py
