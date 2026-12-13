# ref/microsoft

- URL: https://arxiv.org/abs/2306.10209
- commit: `0`
- relevance: core

## Overview

A code-free summary of DeepSpeed papers: ZeRO++, Ulysses, Domino (the code is in the deepspeedai__DeepSpeed record).

## Speed claims

| Citation | Hardware | Scale | Value |
|---|---|---|---|
| up to 2.16x better throughput at 384 GPU scale | unknown | 384 GPU | 2.16 x speedup |

## Techniques

### zeropp-quantized-hierarchical — ZeRO++: block-quantized all-gather, remapping that keeps a weight copy within the node (hpZ), all-to-all-based quantized gradient averaging

- Category `parallelism-data`, Bottleneck communication, network-bandwidth
- Evidence: [https://arxiv.org/abs/2306.10209 · ZeRO++](https://arxiv.org/abs/2306.10209)
- Effect: 4x less communication, up to 2.16x on 384 GPUs (low-bandwidth cluster)
- Use in training: ZeRO-3 on slow networks and with small per-GPU batches.

### ulysses-a2a-sequence-parallel — Ulysses: split along the sequence axis, and switch to the head axis with an all-to-all before and after attention

- Category `parallelism-model`, Bottleneck communication, activation-memory
- Evidence: [https://arxiv.org/abs/2309.14509 · DeepSpeed-Ulysses](https://arxiv.org/abs/2309.14509)
- Effect: 4x longer sequences 2.5x faster than before; communication volume constant when sequence length and devices grow proportionally ()
- Pitfalls: parallelism ≤ number of heads
- Use in training: long-context training.

### tp-batch-split-overlap — Domino: split the batch into independent pieces and overlap one piece's TP communication with another piece's computation

- Category `communication-overlap`, Bottleneck communication
- Evidence: [https://arxiv.org/abs/2409.15241 · Domino](https://arxiv.org/abs/2409.15241)
- Effect: up to 1.3x over Megatron-LM (DGX-H100)
- Use in training: hide TP communication.

## Notes

- The Phi report's infrastructure section and MSCCL could not be read (replaced by the mscclpp record).
