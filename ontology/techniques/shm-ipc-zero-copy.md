# Multiprocess workers write result arrays to shared memory and pass only names through the queue (no pickle copies) (`shm-ipc-zero-copy`)

- Category: `preprocessing-reduction`
- Bottleneck: `memory-roundtrip`, `serialization`
- Repositories: 1

## Cases

### [google/grain](../../analyses/google__grain.md)

- Evidence: [grain/_src/python/dataset/transformations/process_prefetch.py · shared_memory_array.copy_to_shm / enable_shared_memory_output](https://github.com/google/grain/blob/755f33b89d3138132e11642a4a192fbf587c8f08/grain/_src/python/dataset/transformations/process_prefetch.py)
- Use in training: Pass multiprocess env observation arrays via a shared-memory ring buffer with only indices in the queue
- Pitfalls: Small arrays below min_shm_size are passed normally (shared memory creation costs more)
- Pitfalls: Forgetting unlink when draining the queue leaks /dev/shm

```
if isinstance(ds, base.SupportsSharedMemoryOutput):
  ds.enable_shared_memory_output()
...
element = shared_memory_array.copy_to_shm(element, min_size=min_shm_size)
```

