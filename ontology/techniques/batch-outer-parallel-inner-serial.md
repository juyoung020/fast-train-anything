# Batched OCP/sim solvers: OpenMP parallel per problem, library-internal threads fixed to 1 to avoid oversubscription (`batch-outer-parallel-inner-serial`)

- Category: `thread-sync-reduction`
- Bottleneck: `thread-oversubscription`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Batch OCP/sim solver - OpenMP parallel per problem, library-internal threads fixed to 1 to avoid oversubscription

## Cases

### [acados/acados](../../analyses/acados__acados.md)

- Evidence: [interfaces/acados_template/acados_template/acados_ocp_batch_solver.py · AcadosOcpBatchSolver(num_threads_in_batch_solve), {name}_acados_batch_solve](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/interfaces/acados_template/acados_template/acados_ocp_batch_solver.py), [examples/acados_python/tests/test_batch_solvers.py · batch solver tests](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/examples/acados_python/tests/test_batch_solvers.py)
- Use in training: When solving MPC for each of N envs, parallelize per problem and disable solver-internal threads (RL+MPC hybrids, data generation).
- Pitfalls: Thread oversubscription when inner (per-problem stage-parallel) OpenMP overlaps with outer batch parallelism

```
msg = "Note: Please make sure that the acados shared library is compiled with the number of threads set to 1,\n"
msg += "i.e. with the flags -DACADOS_WITH_OPENMP=ON -DACADOS_NUM_THREADS=1.\n"
```

