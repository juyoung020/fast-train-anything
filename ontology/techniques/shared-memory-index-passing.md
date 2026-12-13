# Preallocate trajectory tensors in shared memory and pass only buffer indices (slices) between processes (`shared-memory-index-passing`)

- Category: `data-pipeline`
- Bottleneck: `memory-roundtrip`, `serialization`
- Repositories: 2

Also known as: Workers and parent share shared-memory TensorDict buffers and use pipes only for commands

## Cases

### [alex-petrenko/sample-factory](../../analyses/alex-petrenko__sample-factory.md)

- Evidence: [sample_factory/algo/utils/shared_buffers.py · init_tensor (share_memory_), BufferMgr.__init__ (traj_buffer_queues.put(slice(...)))](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/utils/shared_buffers.py)
- Use in training: In multiprocess collection, replace pickling observations with shared tensors + index queues
- Pitfalls: Fill initial values with MAGIC_FLOAT/MAGIC_INT to make use of uninitialized data obvious (debugging tip)
- Pitfalls: async mode needs two copies (x2), one for sampling and one for training

```
t = t.to(device)
# CUDA tensors are already shared by default
if share and not t.is_cuda:
    t.share_memory_()
self.traj_buffer_queues[device].put(slice(i, i + self.sampling_trajectories_per_iteration))
```

### [pytorch/rl](../../analyses/pytorch__rl.md)

- Evidence: [torchrl/envs/batched_envs.py · _run_worker_pipe_shared_mem, shared_memory=True (default), non_blocking device transfer](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/envs/batched_envs.py)
- Use in training: Write into shared tensor buffers instead of pickling observations
- Pitfalls: If workers report metadata, start with pipes and switch after allocating buffers

```
if self._use_buffers and not self._metadata_from_workers:
    func = _run_worker_pipe_shared_mem
```

