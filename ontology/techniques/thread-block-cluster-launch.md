# When small batches leave SMs idle, split one row across a cluster (16 CTAs), each does top-k, CTA0 gathers via DSMEM for final selection (`thread-block-cluster-launch`)

- Category: `kernel-structure`
- Bottleneck: `gpu-idle`, `low-occupancy`, `memory-bandwidth`
- Repositories: 2

Also known as: Specify Hopper thread block clusters (__cluster_dims__) and check the block count is a multiple of the cluster size / When small batches leave SMs idle, split one row across a cluster (16 CTAs), each doing top-k, then CTA0 gathers via DSMEM for the final selection

## Cases

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- Evidence: [warp/_src/context.py · _validate_cluster_launch](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py)
- Use in training: For large-tile jobs that need distributed shared memory
- Pitfalls: Silently ignored on CC<9.0

### [deepseek-ai/DeepSelect](../../analyses/deepseek-ai__DeepSelect.md)

- Evidence: [csrc/cuda_kernels/v3_cluster/topk_select.cuh · v3_cluster](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh)
- Use in training: For reductions with rows < SMs, spread one row across multiple SMs.

