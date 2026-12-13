# Take thread count from env vars (DRAKE_NUM_THREADS->OMP_NUM_THREADS), capped by hardware concurrency; tests default to 1 thread (`thread-count-env-cap`)

- Category: `thread-sync-reduction`
- Bottleneck: `thread-oversubscription`
- Repositories: 1

Also known as: Take thread count from environment variables (DRAKE_NUM_THREADS -> OMP_NUM_THREADS), cap at hardware concurrency, tests default to 1 thread

## Cases

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- Evidence: [common/parallelism.h · Parallelism::Max (DRAKE_NUM_THREADS, OMP_NUM_THREADS, hardware_concurrency cap)](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/common/parallelism.h)
- Use in training: Tune from one place (environment variable) so that N vector-environment workers x M internal threads do not exceed the core count.
- Pitfalls: If the outside (Python multiprocess or vector environment) is already parallel, the inner Max causes oversubscription - pin it to 1 with the environment variable

