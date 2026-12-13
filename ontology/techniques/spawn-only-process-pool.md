# Force the spawn start method on all platforms + ignore SIGINT during pool creation + global shared pool (`spawn-only-process-pool`)

- Category: `cpu-parallel`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Force spawn start method on all platforms + ignore SIGINT during pool creation + global shared pool

## Cases

### [esa/pygmo2](../../analyses/esa__pygmo2.md)

- Evidence: [pygmo/_mp_utils.py · _get_spawn_context / _make_pool / _temp_disable_sigint](https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/_mp_utils.py)
- Use in training: Multiprocess rollout workers should avoid relying on fork (CUDA context duplication) and let only the main process receive Ctrl+C.
- Pitfalls: Due to CPython, pool init/resize/shutdown cannot happen from other threads (doc warning).
- Pitfalls: Explicitly calling shutdown_pool before exit is recommended.

