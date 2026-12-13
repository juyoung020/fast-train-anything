# cudaMallocAsync/cudaFreeAsync with memory pools (`stream-aware-memory-pool`)

- Category: `memory-layout`
- Bottleneck: `gpu-idle`, `host-sync`, `memory-capacity`
- Repositories: 2

Also known as: Device memory uses a stream-aware pool on CUDA VMM, pinned memory uses a pool on cudaMallocHost, plus preallocation APIs / Put allocation into stream order with cudaMallocAsync/cudaFreeAsync and a memory pool (ReleaseThreshold) to remove device-wide sync and OS allocation cost

## Cases

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- Evidence: [docs/advanced_topics_performance_tuning.rst · Allocator Configuration / Memory Pool Preallocation](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/docs/advanced_topics_performance_tuning.rst), [dali/core/mm/async_pool_test.cu · async pool](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/core/mm/async_pool_test.cu)
- Use in training: Preallocate the memory pool at training start to remove the initial throughput dip
- Pitfalls: Warning that turning the pool off degrades performance "dramatically"; turning VMM off brings cudaFree's pessimistic synchronization and fragmentation
- Pitfalls: Throughput dips temporarily while the pool grows -> PreallocateDeviceMemory/PreallocatePinnedMemory

### [NVIDIA/cuda-samples](../../analyses/NVIDIA__cuda-samples.md)

- Evidence: [cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu · basicStreamOrderAllocation](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu)
- Use in training: Removes cudaMalloc/cudaFree syncs in custom training loops that use temp buffers every iteration
- Pitfalls: Without raising the pool release threshold memory is returned to the OS at every sync point

```
checkCudaErrors(cudaMallocAsync(&d_a, bytes, stream));
...
checkCudaErrors(cudaFreeAsync(d_a, stream));
```

