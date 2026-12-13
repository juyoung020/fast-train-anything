# On PCIe A100 clusters: gradients D2H (GDRCopy), intra-node reduction with CPU SIMD, inter-node allreduce over IB (`cpu-side-allreduce-hfreduce`)

- Category: `parallelism-data`
- Bottleneck: `communication`, `pcie-transfer`
- Repositories: 1

Also known as: On PCIe A100 clusters, move gradients D2H (GDRCopy), reduce within the node with CPU SIMD, and allreduce across nodes over IB - faster than NCCL on nodes without NVLink

## Cases

### [ref/deepseek](../../analyses/ref__deepseek.md)

- Evidence: [https://arxiv.org/abs/2408.14158 · HFReduce](https://arxiv.org/abs/2408.14158)
- Effect: claim: Inter-node 6.3-8.1 GB/s vs NCCL 1.6-4.8 GB/s; source: https://arxiv.org/abs/2408.14158; conditions: 186 MiB, 16-1,440 GPUs
- Use in training: On consumer-grade multi-GPU without fast GPU-to-GPU links, move reduction to the CPU and keep the GPUs on compute.
- Pitfalls: Memory traffic is 24x the data - host memory bandwidth is the upper bound.

