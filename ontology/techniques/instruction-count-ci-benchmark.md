# CI benchmarks on CPU instruction counts instead of time (CodSpeed simulation (`instruction-count-ci-benchmark`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Measure CI benchmarks by CPU instruction count (CodSpeed simulation, including --jobs child processes) instead of time to make them runner-independent, and measure only cold start, where system calls matter, separately in wall clock

## Cases

### [pylint-dev/pylint](../../analyses/pylint-dev__pylint.md)

- Evidence: [tests/benchmark/test_benchmarks.py · module docstring / test_bench_cold_start (wall_clock) / test_bench_cold_start_in_process](https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/tests/benchmark/test_benchmarks.py), [tests/benchmark/test_benchmarks.py · _framework_only_linter / test_bench_framework_only_many_files / test_bench_framework_only_many_files_j2](https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/tests/benchmark/test_benchmarks.py)
- Use in training: Separate kernel and step-function regression checks by instruction count (deterministic) from data-loading and startup time by wall clock to reduce CI noise
- Pitfalls: Simulation omits system calls (disk reads), so I/O and import regressions must be caught separately with wall-clock benchmarks
- Pitfalls: Representative benchmarks alone can miss regressions on specific input paths (astroid 4.3, 9x) - add benchmarks on real package files

```
CodSpeed measures most benchmarks in simulation mode: it counts the CPU
instructions of the test process and of the processes it starts, such as
``--jobs`` workers, instead of time.
```

