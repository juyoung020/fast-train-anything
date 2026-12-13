# Keep all time-varying state in one mjData per thread (`per-thread-model-data-pool`)

- Category: `thread-sync-reduction`
- Bottleneck: `cache-miss`, `load-imbalance`, `lock-contention`, `thread-oversubscription`
- Repositories: 3

Also known as: A pool with per-thread Model/Data copies + OpenMP static batch distribution / Everything time-varying lives in one mjData; one mjData per thread, mjModel shared read-only, no sync, threads = cores with manual work split / Pool of lazily replicated per-thread Contexts + static parallel-for - no shared state or locks

## Cases

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- Evidence: [systems/analysis/batch_eval.cc · BatchEvalUniquePeriodicDiscreteUpdate (context_pool[thread_num] = context.Clone(), StaticParallelForIndexLoop(DegreeOfParallelism(num_threads), ..., ParallelForBackend::BEST_AVAILABLE))](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/systems/analysis/batch_eval.cc)
- Use in training: In CPU batched sim/rollouts, replicate environment state only as many times as threads and let each thread touch only its own, so no mutex is needed.
- Pitfalls: If Context replication costs more than one evaluation, small batches lose (mitigated by lazy replication)

```
std::vector<std::unique_ptr<Context<T>>> context_pool(num_threads);
const auto calc = [&](const int thread_num, const int64_t i) {
  if (!context_pool[thread_num]) context_pool[thread_num] = context.Clone();
  ...
};
StaticParallelForIndexLoop(DegreeOfParallelism(num_threads), 0, num_evals, calc, ParallelForBackend::BEST_AVAILABLE);
```

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- Evidence: [doc/programming/simulation.rst · Multi-threading (siMultithread)](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/programming/simulation.rst), [sample/testspeed.cc · per-thread mjData, per-thread stats](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/sample/testspeed.cc)
- Use in training: CPU vector envs use one worker per core, reuse one sim state per worker, share the model.
- Pitfalls: do not create a thread per work item
- Pitfalls: copying only state then computing may be faster than mj_copyData (docs)

```
Each thread only writes to its own mjData. Therefore no further synchronization among threads is needed.
... we create as many threads as there are processors, and then within the worker function we distribute the
work explicitly among threads. This approach is more efficient because the thread-specific mjData is large compared to the processor cache.
```

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- Evidence: [include/pinocchio/src/algorithm/parallel/aba.hxx · abaInParallel](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/parallel/aba.hxx), [include/pinocchio/multibody/pool.hpp · ModelPoolTpl](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/multibody/pool.hpp)
- Use in training: In CPU-parallel environment batches (a matrix with q, v, tau as columns), pre-creating thread-local workspaces runs the batch step without shared-state contention
- Pitfalls: An error if num_threads exceeds the pool size (checked)
- Pitfalls: If workload differs per entity, static scheduling creates imbalance

```
#pragma omp parallel for schedule(static) // same computational cost for all threads
for (i = 0; i < batch_size; i++) {
  const int thread_id = omp_get_thread_num();
  Data & data = datas[(size_t)thread_id];
  res.col(i) = aba(model, data, q.col(i), v.col(i), tau.col(i), Convention::WORLD); }
```

