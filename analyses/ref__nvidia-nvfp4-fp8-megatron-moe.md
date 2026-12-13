# ref/nvidia

- URL: https://arxiv.org/abs/2509.25149
- commit: `0`
- relevance: core

## Overview

NVIDIA public documents: the NVFP4 pretraining recipe (12B, 10T tokens), the FP8/MXFP8 blog, and the Megatron Core MoE technical report (2603.07685).

## Speed claims

| Citation | Hardware | Scale | Value |
|---|---|---|---|
| achieves 1,233/1,048 TFLOPS/GPU for DeepSeek-V3-685B | GB300 / GB200 | DeepSeek-V3 685B | 1233 TFLOPS/GPU |

## Techniques

### nvfp4-pretraining-recipe — NVFP4 pretraining: 16-element blocks with E4M3 scales + an FP32 tensor scale, 16x16 2D scales for weights, a 16x16 random Hadamard only on Wgrad inputs, stochastic rounding of gradients, ~16% of linear layers (first 2 and last 8 blocks) in BF16, and a switch to BF16 just before decay

- Category `low-precision-training`, Bottleneck compute-bound, numerical-drift
- Evidence: [https://arxiv.org/abs/2509.25149 · NVFP4 recipe](https://arxiv.org/abs/2509.25149)
- Effect: MMLU-Pro 62.58 vs FP8 62.62; switching to BF16 after 8.2T tokens cuts the relative loss error from 1.5% to 0.5%; MXFP4 needs 36% more tokens for the same loss (12B, 10T tokens)
- Pitfalls: high-precision layers are under 15%, mostly at the end
- Use in training: the combination of layer selection, Hadamard and SR for Blackwell FP4 training.

### hadamard-rotation-incoherence — a fixed random-sign 16x16 Hadamard only on the Wgrad GEMM input (shared by all layers)

- Category `quantization`, Bottleneck numerical-drift
- Evidence: [https://arxiv.org/html/2509.25149v2 · Random Hadamard transform](https://arxiv.org/html/2509.25149v2)
- Use in training: spread out FP4 gradient outliers.

### moe-parallel-folding — Parallel Folding: different parallel configurations for attention and MoE layers (e.g., attention TP4, MoE ETP1 and a large EP)

- Category `parallelism-model`, Bottleneck communication
- Evidence: [https://arxiv.org/abs/2603.07685 · Parallel Folding](https://arxiv.org/abs/2603.07685)
- Effect: EP all-to-all share from 30-40% to under 5% (including overlap), expert-communication overlap 93% (DeepSeek-V3 H100)
- Pitfalls: DeepEP overlap uses 20 SMs per GPU, costing ~20% of GEMM efficiency
- Use in training: separate the optimal parallelization of the MoE and dense parts.

### selective-activation-recompute — fine-grained recomputation: recompute only the MLA up-proj, SwiGLU and LayerNorm

- Category `memory-saving`, Bottleneck activation-memory
- Evidence: [https://arxiv.org/html/2603.07685v2 · 4.1.4 Table 4](https://arxiv.org/html/2603.07685v2)
- Effect: saves 42.4 GB per GPU with under 5% compute overhead (DeepSeek-V3 256 GPUs)
- Use in training: pick and recompute only cheap operations.

### cuda-graph-capture — partial CUDA graphs for MoE: capture only the static parts, with dispatch to combine outside

- Category `launch-sync`, Bottleneck launch-overhead, host-sync
- Evidence: [https://arxiv.org/html/2603.07685v2 · 4.3.6 CUDA Graphs](https://arxiv.org/html/2603.07685v2)
- Effect: GB200 DeepSeek-V3 end to end ~10%, ~7 GB of extra memory ()
- Pitfalls: the dynamic shapes of dropless MoE need host synchronization: use it with synchronization-free kernels
- Use in training: remove the CPU launch bottleneck.

### mxfp8-block-scaled-training — FP8 recipes: delayed scaling (amax history) vs current scaling, MXFP8 32-blocks E8M0

- Category `low-precision-training`, Bottleneck compute-bound
- Evidence: [https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training/ · FP8 recipes](https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training/)
- Effect: FP8 end to end 10-25% on large MoE, ~16 GB (12%) saved by storing FP8 activations ()
- Pitfalls: with delayed scaling a momentary spike contaminates the history
- Use in training: tensor scaling on Hopper, MXFP8 on Blackwell.

## Anti-patterns

- An unoptimized all-to-all takes up to 60% of DeepSeek-V3-style training time (https://arxiv.org/abs/2603.07685)

## Notes

- For the Nemotron report and the NeMo-RL document, see another record (NVIDIA-NeMo__RL).
