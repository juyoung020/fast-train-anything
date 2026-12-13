# Threads per parallel kernel call = evaluations/GRAIN (10,000) (min 1, capped by point count); small calls stay single-threaded to avoid gather cost (`work-grain-thread-count`)

- Category: `thread-sync-reduction`
- Bottleneck: `launch-overhead`, `thread-oversubscription`
- Repositories: 1

Also known as: Per parallel kernel call, threads = evaluations/GRAIN (10,000) (min 1, capped at point count) — small calls run single-threaded to avoid barrier cost

## Cases

### [camUrban/PteraSoftware](../../analyses/camUrban__PteraSoftware.md)

- Evidence: [pterasoftware/_aerodynamics_functions.py · GRAIN / threads_for_launch](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_aerodynamics_functions.py), [pterasoftware/_aerodynamics_functions.py · collapsed_velocities_from_ring_vortices (numba.set_num_threads ... restored in finally)](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_aerodynamics_functions.py)
- Use in training: With few envs, do not wake the whole CPU thread pool; set threads from entities x cost / grain (single thread for small batches).
- Pitfalls: Threads beyond the parallel axis (points) only add barrier cost with no work — cap at point count
- Pitfalls: Reads and respects the user-set thread mask and restores it in finally

```
# Sized so a thread's share of the work takes several times longer than the cost
# of rallying the thread pool: waking its threads, splitting the work, and waiting for
# the slowest member to finish. ... The grain is expressed as
# work per thread rather than as a core count, so it transfers across machines
GRAIN = 10_000
return min(max(evaluations // GRAIN, 1), max(num_points, 1))
```

