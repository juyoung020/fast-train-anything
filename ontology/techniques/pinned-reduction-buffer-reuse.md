# Reallocate device/pinned host reduction buffers only when size grows; fall back to pageable memory if pinning fails (`pinned-reduction-buffer-reuse`)

- Category: `memory-layout`
- Bottleneck: `host-sync`, `pcie-transfer`
- Repositories: 1

Also known as: Device/pinned host buffers for reduction results reallocated only when size grows; falls back to regular memory if pinned allocation fails

## Cases

### [llnl/sundials](../../analyses/llnl__sundials.md)

- Evidence: [src/nvector/cuda/nvector_cuda.cu · InitializeReductionBuffer (reduce_buffer_dev, reduce_buffer_host, 'Allocate pinned memory on the host')](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/nvector/cuda/nvector_cuda.cu)
- Use in training: If a scalar (norm, reward sum) must be read from GPU every step, reuse a pinned buffer to cut allocation and transfer latency.

