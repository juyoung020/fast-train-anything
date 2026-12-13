# Signal worker completion via shared-memory byte flag spin polling instead of mp.Event (no syscalls), timeout and liveness check every 65536 spins (`shm-flag-spin-wait`)

- Category: `thread-sync-reduction`
- Bottleneck: `host-sync`, `lock-contention`, `tail-latency`
- Repositories: 1

Also known as: Signal worker completion by spin-polling a shared-memory byte flag instead of mp.Event (removing system calls), with a timeout and liveness check every 65536 iterations

## Cases

### [pytorch/rl](../../analyses/pytorch__rl.md)

- Evidence: [torchrl/envs/batched_envs.py · ParallelEnv._wait_for_workers, _shm_done_flags = mp.RawArray("b", _num_workers)](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/envs/batched_envs.py)
- Use in training: When running lightweight envs with microsecond-scale steps across multiple processes, switch to a shared-flag spin if synchronization latency dominates
- Pitfalls: The spin continuously occupies one parent core - it competes with workers on machines short of cores
- Pitfalls: The pipe path (no buffers) still uses mp.Event/pipe

```
# Shared-memory done flags: workers write 1 when done, parent spin-polls.
# Eliminates futex syscalls from mp.Event on the critical path.
self._shm_done_flags = mp.RawArray("b", _num_workers)
if (n_spins & 0xFFFF) == 0:  # every 65536 spins (~1ms on modern CPUs)
```

