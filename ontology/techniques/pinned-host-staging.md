# DataLoader num_workers>0 + pin_memory=True to overlap input prep and transfer with training (`pinned-host-staging`)

- Category: `data-pipeline`
- Bottleneck: `dataloader-stall`, `gpu-idle`, `host-sync`, `pcie-transfer`, `preprocessing-cost`
- Repositories: 5

Also known as: DataLoader num_workers>0 + pin_memory=True to overlap input preparation and transfer with training / GPU->CPU copies through a reusable pinned memory pool (per-size sets, cudaHostRegister) / Keep CPU-environment observation, action and reward buffers in cudaHostAlloc pinned memory and copy asynchronously / Keep checkpoint weights resident in reusable pinned memory (in-place unpin supported) / Overlap H2D/D2H with kernels using cuda::make_pinned_buffer + per-stream async copies

## Cases

### [ByteDance-Seed/ByteCheckpoint](../../analyses/ByteDance-Seed__ByteCheckpoint.md)

- Evidence: [bytecheckpoint/engine/memory_pool.py · PinnedMemoryPool._allocate / copy_gpu_tensor_to_cpu_pinned_mem_pool](https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/engine/memory_pool.py)
- Use in training: Eliminates the cost (seconds) of allocating pinned memory every checkpoint; offload same-shaped state into reusable buffers.
- Pitfalls: Calling _deallocate before the refcount hits 0 re-registers the same range, giving cudaErrorHostMemoryAlreadyRegistered (712)
- Pitfalls: Reuses only exact size matches (no larger-block reuse) - simple but can fragment

```
s = self._m[nbytes]
if not s:
    cpu_tensor = torch.empty([nbytes], dtype=torch.uint8).share_memory_()
    register(cpu_tensor.data_ptr(), cpu_tensor.numel()*cpu_tensor.element_size(), 0)
    s.add(untyped_storage(cpu_tensor))
return s.pop()
```

### [MoonshotAI/checkpoint-engine](../../analyses/MoonshotAI__checkpoint-engine.md)

- Evidence: [checkpoint_engine/pin_memory.py · pin memory pool](https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/checkpoint_engine/pin_memory.py), [tests/test_reuse_pin_memory.py · reuse pin memory test](https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/tests/test_reuse_pin_memory.py)
- Use in training: Avoids re-allocating pinned memory on every update.

### [NVIDIA/accelerated-computing-hub](../../analyses/NVIDIA__accelerated-computing-hub.md)

- Evidence: [resources/blogs/modern_cuda_cpp_blogpost/code_steps/6_span_nvtx_cub_container_pinned_stream.cu · cuda::make_pinned_buffer / cuda::stream](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/resources/blogs/modern_cuda_cpp_blogpost/code_steps/6_span_nvtx_cub_container_pinned_stream.cu), [tutorials/cuda-cpp/notebooks/02.03-Streams/Solutions/copy-overlap.cpp · copy-overlap](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/cuda-cpp/notebooks/02.03-Streams/Solutions/copy-overlap.cpp), [https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/ · 10.1 Data Transfer Between Host and Device (pinned memory, cudaMemcpyAsync, staged concurrent copy and execute)](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- Use in training: Pinned ring + streams when sending observations from CPU sim to GPU policy
- Pitfalls: Best Practices: pinned memory is a scarce resource, do not overuse
- Pitfalls: Default-stream operations wait for all earlier work - use non-default streams

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- Evidence: [src/pufferl.cu · cudaHostAlloc(&vec->observations, ..., cudaHostAllocPortable), cudaMemcpyAsync actions D2H](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu)
- Use in training: In the CPU sim -> GPU policy path, let the env write directly into pinned memory to remove intermediate copies and page-locking cost

```
cudaHostAlloc((void**)&vec->observations, obs_bytes, cudaHostAllocPortable);
cudaMemcpyAsync(&vec->actions[agent_start * NUM_ATNS], ..., cudaMemcpyDeviceToHost, stream);
```

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- Evidence: [https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html · Enable asynchronous data loading and augmentation](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html), [https://huggingface.co/docs/transformers/main/en/perf_train_gpu_one · Data preloading: dataloader_pin_memory / dataloader_num_workers](https://huggingface.co/docs/transformers/main/en/perf_train_gpu_one)
- Use in training: Hide offline-RL and imitation-learning data loading behind GPU compute
- Pitfalls: Default num_workers=0 (synchronous loading)

