# microsoft/Tutel

- URL: https://github.com/microsoft/Tutel
- commit: `f6610fd55b6b694ad9f033306b87cf37468f87c3`
- relevance: core

## Overview

Microsoft's MoE library. Zero-cost switching of parallelism (DP/EP/MP) at run time (adaptive_r), overlapping by splitting the all-to-all and the expert FFN (a2a_ffn_overlap_degree), a two-stage (2DH) all-to-all from within the node to between nodes, and sparse-dispatch JIT kernels.

## Speed claims

| Citation | Hardware | Scale | Value |
|---|---|---|---|
| 4.96x and 5.75x speedup of a single MoE layer over 16 and 2,048 A100 GPUs | A100 | 16 / 2048 GPU | 5.75 x speedup |

## Techniques

### adaptive-moe-parallelism-switch — arrange weights so that changing the DP/EP/MP combination with adaptive_r at every iteration has no weight-relocation cost

- Category `parallelism-model`, Bottleneck load-imbalance, communication
- Evidence: [tutel/impls/moe_layer.py · adaptive_r](https://github.com/microsoft/Tutel/blob/f6610fd55b6b694ad9f033306b87cf37468f87c3/tutel/impls/moe_layer.py)
- Use in training: in MoE where the routing load changes, choose the parallelism with the least communication at each stage.

### hierarchical-2d-all-to-all — 2DH all-to-all: gather first inside the node (NVLink), then one large message between nodes

- Category `communication-overlap`, Bottleneck communication, network-bandwidth
- Evidence: [tutel/impls/communicate.py · use_2dh / local_size](https://github.com/microsoft/Tutel/blob/f6610fd55b6b694ad9f033306b87cf37468f87c3/tutel/impls/communicate.py)
- Pitfalls: nproc_per_node must equal the node's actual number of GPUs, and it pays off only at large scale
- Use in training: with EP on hundreds of GPUs or more, reduces many small messages.

### expert-parallel-all-to-all — split the all-to-all and the expert FFN into degree pieces along the capacity axis and overlap them in a pipeline

- Category `communication-overlap`, Bottleneck communication, gpu-idle
- Evidence: [tutel/impls/overlap.py · a2a_ffn_overlap_forward](https://github.com/microsoft/Tutel/blob/f6610fd55b6b694ad9f033306b87cf37468f87c3/tutel/impls/overlap.py)

```
split_size = input.shape[split_dim] // a2a_ffn_overlap_degree
input_split = input.split(split_size, dim=split_dim)
```
- Use in training: hide EP communication behind expert computation.

## Notes

- The recent README has changed to focus on inference serving.
