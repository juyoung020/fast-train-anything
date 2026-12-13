# Threading off by default (explicitly enabled at configure) + per-loop thread counts (JC/IC/JR/IR_NT) (`thread-oversubscription-guard`)

- Category: `thread-sync-reduction`
- Bottleneck: `cache-miss`, `thread-oversubscription`
- Repositories: 6

Also known as: In batched solves cap outer workers x inner threads at 8. Small NLPs run as 8 workers x 1 thread, using dedicated threads instead of a thread pool / Limit BLAS internal thread count with OPENBLAS_NUM_THREADS, stop at block boundaries with cancellation polling (openblas_cancel_poll) / Limit parent-process torch threads to (total - worker count) and workers to num_sub_threads (default 1) to prevent oversubscription / OpenMP parallel sort off by default; even when on, only used for arrays above a size threshold / Pin one compute thread per parallel worker to prevent oversubscription / Threading off by default (explicitly enabled at configure) + per-loop thread counts (JC/IC/JR/IR_NT) — prevents nested oversubscription with outer parallelism (processes/OpenMP)

## Cases

### [OpenMathLib/OpenBLAS](../../analyses/OpenMathLib__OpenBLAS.md)

- Evidence: [driver/level3/level3.c · openblas_cancel_poll](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/driver/level3/level3.c)
- Use in training: OPENBLAS_NUM_THREADS=1 in PyTorch DataLoader workers and env processes
- Pitfalls: Inferred - creating an OpenBLAS thread pool per data-loader worker process oversubscribes cores - use 1 in workers

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- Evidence: [AirOptimizer.m · maxNumCompThreads(1)](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/AirOptimizer.m)
- Use in training: Pin 1 thread per worker so N env processes x M internal BLAS/OMP threads do not exceed the cores
- Pitfalls: Called only in the client session - pool-worker-side settings rely on MATLAB defaults (workers are single-threaded by default)

```
n_processors=128;
maxNumCompThreads(1);
```

### [dietmarwo/SQP-craft](../../analyses/dietmarwo__SQP-craft.md)

- Evidence: [crates/sqp/src/batch.rs · try_solve_many](https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/sqp/src/batch.rs)
- Use in training: Parallelizing again inside parallel evaluation oversubscribes cores. Explicitly cap the outer x inner budget and parallelize small jobs only at the outer level.
- Pitfalls: Models and backends are created in each worker, so Send/Sync is not needed

```
if workers == 0 || workers > 8 || workers.saturating_mul(options.threads) > 8 {
// Dedicated threads, not a pool: a solve's inner kernels then block
// instead of starting another task on the same stack.
```

### [flame/blis](../../analyses/flame__blis.md)

- Evidence: [docs/Multithreading.md · BLIS disables multithreading by default / BLIS_JC_NT etc.](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/docs/Multithreading.md)
- Use in training: If N vector-env workers each call BLAS, set BLAS threads to 1 — cores = workers × BLAS threads

```
BLIS disables multithreading by default. In order to allow multithreaded parallelism from BLIS,
you must first enable multithreading explicitly at configure-time.
```

### [intel/x86-simd-sort](../../analyses/intel__x86-simd-sort.md)

- Evidence: [README.md · Build using OpenMP](https://github.com/intel/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/README.md)
- Use in training: Decide parallelism by size threshold so small arrays do not use threads

```
OpenMP-based parallel sorting routines are used for arrays larger than a
```

### [pytorch/rl](../../analyses/pytorch__rl.md)

- Evidence: [torchrl/envs/batched_envs.py · ParallelEnv._start_workers (num_threads = max(1, torch.get_num_threads() - self.num_workers)), num_sub_threads](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/envs/batched_envs.py)
- Use in training: Prevents the oversubscription of N env processes x default intra-op threads per process = cores squared
- Pitfalls: On shutdown it reverts to initial_num_threads

```
num_threads = max(1, torch.get_num_threads() - self.num_workers)  # 1 more thread for this proc
if self.num_threads != torch.get_num_threads():
    torch.set_num_threads(self.num_threads)
```

