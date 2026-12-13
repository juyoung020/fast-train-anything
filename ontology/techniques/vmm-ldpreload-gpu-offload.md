# LD_PRELOAD replaces the caching allocator's cudaMalloc/cudaFree with CUDA VMM APIs to release and restore training-process GPU memory wholesale (`vmm-ldpreload-gpu-offload`)

- Category: `gpu-residency`
- Bottleneck: `kv-cache-memory`, `memory-capacity`
- Repositories: 1

Also known as: Swap the caching allocator's cudaMalloc/cudaFree for the CUDA VMM API via LD_PRELOAD to release and restore the training process's GPU memory wholesale

## Cases

### [THUDM/slime](../../analyses/THUDM__slime.md)

- Evidence: [docs/en/blogs/release_v0.1.0.md · How to Offload GPU Tensors Generically (torch_memory_saver)](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/blogs/release_v0.1.0.md)
- Effect: claim: Megatron residual memory 15-18GB -> 3-5GB, mem_fraction 0.7-0.8 possible; source: docs/en/blogs/release_v0.1.0.md; conditions: MoE, including NCCL offload
- Use in training: When training and generation use the same GPU alternately, release only physical memory without tracking down every tensor reference
- Pitfalls: Replacing everything with CUDAPluggableAllocator loses caching, causing fragmentation and OOM -> replace only the cudaMalloc layer
- Pitfalls: VMM and cudaIPC (cudaIpcGetMemHandle) are incompatible -> turn off for IPC weight sharing and DeepEP

