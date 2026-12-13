# Parallel split along the time axis (`time-parallel-condensing`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `load-imbalance`
- Repositories: 1

Also known as: Parallel condensing per time interval followed by block-tridiagonal system LDL

## Cases

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- Evidence: [include/aligator/gar/parallel-solver.hxx · ParallelRiccatiSolver::backward (get_work, symmetricBlockTridiagSolve)](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/gar/parallel-solver.hxx)
- Use in training: When using long-horizon MPC as a policy teacher and data generator, split the time axis across threads to cut solve time
- Pitfalls: rollout_type=LINEAR and linear_solver_choice=PARALLEL must be enabled together
- Pitfalls: Short horizons lose from condensing overhead (seed memo)
- Pitfalls: Pinning to P-cores only with OMP_PLACES is needed

```
constexpr workrange_t get_work(uint horz, uint thread_id, uint num_threads) {
  uint start = thread_id * (horz + 1) / num_threads; ... }
#pragma omp parallel num_threads(numThreads_)
{ uint i = (uint)omp::get_thread_id(); ... Kernel::backwardImpl(stview, mueq, dtview); }
symmetricBlockTridiagSolve<ArMat>(sub, diag, super, kkt_sol_view, ldlt);
```

