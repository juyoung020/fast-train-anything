# pylint-dev/pylint

## Overview
A Python static analyzer. Distant from the compute domain, but the process-parallel structure and the CI benchmark design are directly usable for training infrastructure, so partial.

## Speed claims
| Claim | Value | Note |
|---|---|---|
| astroid 4.3 regression (astropy test_quantity.py) | 9x slower | Not caught by other benchmarks |
| Cold-start wall-clock variation | about 30% | GitHub runner noise |

## Techniques
1. **Send state once at worker initialization** (`pylint/lint/parallel.py::_worker_initialize/check_parallel`): a dill linter as the initializer, tasks are only file paths, map/reduce merge.
2. **cgroup-aware worker count** (`pylint/lint/run.py::_cpu_count`): the minimum of cpu.max, cfs_quota and affinity, Windows cap of 56.
3. **Instruction-count CI benchmark** (`tests/benchmark/test_benchmarks.py`): CodSpeed simulation, wall time only for cold start.

## Verification and measurement
CodSpeed PR benchmarks (call graph). Framework-only benchmarks separate checker cost.

## Anti-patterns
Having only representative benchmarks missed a 9x regression on a specific input path → handled by adding real-package-file benchmarks.

## Sources
- https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/pylint/lint/parallel.py
- https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/pylint/lint/run.py
- https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/tests/benchmark/test_benchmarks.py
- https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/pylint/lint/caching.py
