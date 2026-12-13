# Thread pool runs nogil compiled kernels pulling the next chunk via a shared counter (about 4 chunks per thread, at least 8 blocks), bit-identical results (`nogil-dynamic-part-scheduling`)

- Category: `cpu-parallel`
- Bottleneck: `load-imbalance`, `straggler`
- Repositories: 1

Also known as: A thread pool executes a nogil-compiled kernel with threads taking the next piece via a shared counter (about 4 pieces per thread, minimum 8 blocks), with bit-identical results

## Cases

### [optiland/optiland](../../analyses/optiland__optiland.md)

- Evidence: [optiland/surfaces/_trace_plan.py · _run_kernel / _run_parts (_PARTS_PER_THREAD=4, _MIN_PART_BLOCKS=8, _MIN_THREADED_RAYS=8192)](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/surfaces/_trace_plan.py)
- Use in training: Divide CPU multi-environment steps into small pieces + a dynamic queue instead of static partitioning to reduce the effect of slow cores
- Pitfalls: NumPy operations take the GIL at start, so the absorption-strength computation stage is limited to at most 4 threads
- Pitfalls: Pool threads do not have the calling thread's context vars (epoch, etc.)

```
# the calling thread and the n - 1 threads of a private pool take the next part from a
# shared counter until no part is left, so a thread that the system slows down does not hold back the others.
```

