# Parallelize per-stage horizon linearization and memory linking with omp for nowait, restore thread count after (`openmp-stage-parallel`)

- Category: `cpu-parallel`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Parallelize per-stage linearization and memory linking over the horizon with omp for nowait, restore thread count afterwards

## Cases

### [acados/acados](../../analyses/acados__acados.md)

- Evidence: [acados/ocp_nlp/ocp_nlp_common.c · ocp_nlp_alias_memory_to_submodules (#pragma omp for nowait), opts->num_threads](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_nlp/ocp_nlp_common.c), [acados/ocp_nlp/ocp_nlp_sqp_rti.c · omp_set_num_threads(num_threads_bkp)](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_nlp/ocp_nlp_sqp_rti.c)
- Use in training: Parallelize independent per-stage horizon work (integration, linearization) with nowait, without barriers.
- Pitfalls: With few stages, thread creation cost exceeds the gain

