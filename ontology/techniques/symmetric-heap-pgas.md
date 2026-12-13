# Symmetric heap with buffers at the same offset on every GPU: remote address = offset addition (`symmetric-heap-pgas`)

- Category: `memory-layout`
- Bottleneck: `communication`, `developer-time`
- Repositories: 1

Also known as: Symmetric heap where every GPU allocates buffers at the same offset, so remote address computation is an offset addition

## Cases

### [NVIDIA/nvshmem](../../analyses/NVIDIA__nvshmem.md)

- Evidence: [README.md · symmetric memory for one-sided transfers](https://github.com/NVIDIA/nvshmem/blob/213046a97553aec744ec41caa7b1eb77dfba806b/README.md)
- Use in training: Allocating multi-GPU sim halo buffers symmetrically lets kernels put directly into neighbor GPU memory
- Pitfalls: Symmetric allocation is a collective call, so all PEs must allocate in the same order

