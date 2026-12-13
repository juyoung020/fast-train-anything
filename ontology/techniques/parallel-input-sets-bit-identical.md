# Solve many input parameter sets in parallel on a rayon pool, bit-identical to the serial loop (`parallel-input-sets-bit-identical`)

- Category: `cpu-parallel`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Solve multiple input-parameter sets in parallel with a rayon pool, bit-identical to the serial loop

## Cases

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- Evidence: [packages/pybamm-rust/pybamm-core/src/solver/batch.rs · PreparedSolver::solve fan-out](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/solver/batch.rs), [packages/pybamm/src/pybamm/solvers/idaklu_solver.py · options num_threads / num_solvers](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/src/pybamm/solvers/idaklu_solver.py)
- Use in training: Solve a batch of parameter-randomized environments in parallel on cores but pin identical-to-serial results with a test
- Pitfalls: The faer global parallelism setting is process-wide - if the host turns it off, calls that read that setting panic (dedicated test)

```
//! A fan-out over PreparedSolver::solve, so a batch is bit-identical to the serial loop.
//! Runs on the ambient rayon pool; wrap the call in ThreadPool::install to set its width.
```

