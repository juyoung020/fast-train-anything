# esa/pygmo2 — island-model parallel optimization (relevance: partial)

## Overview
A Python binding on top of pagmo2 (C++). The algorithm core (CMA-ES, NSGA-II, SADE, PSO, IPOPT and NLopt wrappers, etc.) is on the C++ side. This repository has the Python islands (`mp_island`, `ipyparallel_island`) and batch evaluators (`mp_bfe`, `ipyparallel_bfe`). There are no speed numbers.

## Techniques
1. **Asynchronous generalized island model**: each island evolves independently, migrates along a topology, and selects with migration policies (s_policy, r_policy). Gets parallelism and population diversity together.
2. **Batch fitness evaluator (bfe) separated from the algorithm**: a bundle of decision vectors is passed at once. The problem is serialized only once with `pickle.dumps(prob)` and sent with `map_async(..., chunksize)`. Pitfall: without chunksize, one dv is one task, so if fitness is cheap, IPC cost dominates.
3. **Forced spawn + SIGINT-ignoring pool** (`_mp_utils.py`): prevents platform-specific behavior that relies on fork. Only the main process receives Ctrl+C. The pool is shared globally.
4. **Thread-safety level declaration**: Python problem objects are `thread_safety::none`, so thread islands cannot be used and process islands are used. `gil_thread_ensurer` handles acquiring the GIL.

## Use in training
- Run HPO, ES and PBT per island and migrate top individuals.
- Separating the algorithm and the evaluator lets you swap in only the evaluator as a GPU batch rollout.
- Launch rollout workers with spawn (CUDA and fork must not be used together).

## Anti-patterns
- Throwing a cheap fitness function at a process pool without chunksize.

## Sources
- https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/_py_bfes.py
- https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/_py_islands.py
- https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/_mp_utils.py
- https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/problem.cpp
