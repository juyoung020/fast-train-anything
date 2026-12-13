# Reduce in the switch with NVSwitch multicast multimem.ld_reduce (NVLS) (`nvls-multimem-reduce`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `memory-bandwidth`
- Repositories: 1

## Cases

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- Evidence: [src/device/prims_simple.h · multimem.ld_reduce.acquire.sys.global](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_simple.h), [src/device/common_kernel.h · applyLoadMultimem](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/common_kernel.h)
- Use in training: On NVSwitch servers, offload reduction to the switch to cut SM use and overlap with compute
- Pitfalls: Requires Hopper or later + NVSwitch, not applicable to consumer GPUs

