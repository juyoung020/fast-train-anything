# Overlap the previous kernel's tail with the next kernel's prologue via PDL (griddepcontrol / cudaGridDependencySynchronize) (`programmatic-dependent-launch`)

- Category: `launch-sync`
- Bottleneck: `gpu-idle`, `latency-bound`, `launch-overhead`, `tail-latency`
- Repositories: 3

Also known as: Overlap the tail of the previous kernel with the prologue of the next using PDL (griddepcontrol / cudaGridDependencySynchronize) / Overlap with the previous kernel's tail via T.pdl_sync() at kernel head (get_pdl setting) / Use PDL to overlap the tail of the preceding kernel (split-KV) with the start of the next (combine)

## Cases

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- Evidence: [cpp/kernels/xqa/defines.h · ENABLE_PDL (0 no PDL, 1 naive, 2 aggressive)](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/defines.h), [cpp/kernels/xqa/mha_sm90.cu · preExit, acqBulk](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/mha_sm90.cu), [cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu · allreduce_fusion_kernel_oneshot_lamport (cudaGridDependencySynchronize)](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/communicationKernels/allReduceFusionKernels.cu)
- Use in training: Reduces idle time between launches in decode and env steps with chains of small kernels (together with CUDA Graph)
- Pitfalls: Reads depending on the previous kernel's output must come after the dependency sync - before it, only address computation and constant loads

### [deepseek-ai/FlashMLA](../../analyses/deepseek-ai__FlashMLA.md)

- Evidence: [docs/20250422-new-kernel-deep-dive.md · Programmatic Dependent Launch](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)
- Use in training: Fill launch gaps between consecutive small kernels (step -> reward -> reset) with PDL
- Pitfalls: The next kernel must not read the previous kernel's results before griddepcontrol.wait

### [deepseek-ai/TileKernels](../../analyses/deepseek-ai__TileKernels.md)

- Evidence: [tile_kernels/mhc/sinkhorn_cuda.py · T.pdl_sync()](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/mhc/sinkhorn_cuda.py)
- Use in training: Reduce launch gaps in chains of small kernels.

