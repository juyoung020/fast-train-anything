# Measure throughput per GPU partition mode (SPX/CPX, NPS) and choose differently for single vs multi-GPU (`gpu-partition-mode-sweep`)

- Category: `measurement`
- Bottleneck: `communication`, `low-occupancy`
- Repositories: 1

## Cases

### [llnl/professor](../../analyses/llnl__professor.md)

- Evidence: [docs/mi355x_partition_modes.md · Single physical GPU: throughput by mode](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/docs/mi355x_partition_modes.md)
- Effect: claim: single GPU CPX/NPS1 +9.8 %, -31 % on 4 GPUs; source: docs/mi355x_partition_modes.md; conditions: MI355X, 512x512 fp32, compile
- Use in training: If a small model cannot fill one GPU, fill it via GPU partitioning (MIG/CPX) or multiple processes per GPU; use whole GPUs for multi-GPU DDP.
- Pitfalls: Docs state that on small datasets steps per rank are too few, creating an illusion of strong scaling.

