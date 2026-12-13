# ref/meta

- URL: https://arxiv.org/abs/2407.21783
- commit: `0`
- relevance: core

## Overview

A collection of code-free techniques from Meta's public documents (Llama 3 paper 3.3 infrastructure, Llama 4 blog, PyTorch blog Float8+FSDP2 and Async TP).

## Speed claims

| Citation | Hardware | Scale | Value |
|---|---|---|---|
| 8,192 | 8 | 1 | 16 | 64 | 8,192 | 32 | 16M | 430 | 43% | H100 80GB | Llama 3 405B, 8192 GPU, TP8 PP16 DP64 | 43 % MFU |
| while pre-training our Llama 4 Behemoth model using FP8 and 32K GPUs, we achieved 390 TFLOPs/GPU | 32K GPU | Llama 4 Behemoth | 390 TFLOPs/GPU |
| 70B | 956 | 1430 | 50% | H100 | Llama3 70B, seq 8K | 1.5 x speedup |

## Techniques

### parallelism-dim-ordering-bandwidth — 4D parallelism order [TP, CP, PP, DP (FSDP)]: put the axis needing the most bandwidth innermost (NVLink inside the server)

- Category `parallelism-model`, Bottleneck communication, network-bandwidth
- Evidence: [https://arxiv.org/abs/2407.21783 · 3.3.2 Parallelism for Model Scaling, Table 4](https://arxiv.org/abs/2407.21783)
- Effect: BF16 MFU 38-43% on 16K H100s (Table 4)
- Use in training: place parallel axes on inner links in decreasing order of communication volume.

### pp-stage-layer-balancing — remove one transformer layer from the first and last PP stages to balance embedding and output-layer memory and compute, and make the microbatch count N independent of the number of stages

- Category `parallelism-model`, Bottleneck load-imbalance, memory-capacity
- Evidence: [https://arxiv.org/abs/2407.21783 · 3.3.2 Pipeline parallelism improvements](https://arxiv.org/abs/2407.21783)
- Effect: together with immediate release of unneeded tensors, 8K-token pretraining without activation recomputation (405B)
- Use in training: resolve imbalance at the ends of PP.

### cp-allgather-kv — context parallelism uses a K/V all-gather instead of a ring, and splits the sequence into 2×CP pieces to balance the causal-mask load (K/V are small thanks to GQA)

- Category `parallelism-model`, Bottleneck communication, load-imbalance
- Evidence: [https://arxiv.org/abs/2407.21783 · 3.3.2 Context parallelism](https://arxiv.org/abs/2407.21783)
- Use in training: 128K-context training.

### fp32-grad-reduce — gradient accumulation across microbatches and the FSDP reduce-scatter in FP32

- Category `precision`, Bottleneck numerical-drift
- Evidence: [https://arxiv.org/abs/2407.21783 · 3.3.2 Numerical stability](https://arxiv.org/abs/2407.21783)
- Use in training: prevent bf16 accumulation error in large-scale DP.

### collective-flight-recorder — find the cause of hangs quickly with the NCCL flight recorder (a ring-buffer record of collective communication) + online configuration-change tracking + slow-rank detection

- Category `diagnose`, Bottleneck straggler, gpu-idle
- Evidence: [https://arxiv.org/abs/2407.21783 · 3.3.4 Reliability](https://arxiv.org/abs/2407.21783)
- Effect: 419 unplanned interruptions in 54 days (78% hardware, GPUs 30.1%, HBM3 17.2%) yet effective training time above 90% with 3 manual interventions (16K H100)
- Pitfalls: midday temperature gives a 1-2% daily throughput swing, and synchronized power swings of tens of MW
- Use in training: pinpoint hangs and slowness of big jobs at the rank level.

### fp8-weight-allgather — do the FSDP2 weight all-gather itself in float8 + stack the amax of all layers at once to precompute scales (precompute_float8_dynamic_scale_for_fsdp)

- Category `low-precision-training`, Bottleneck communication, compute-bound
- Evidence: [https://pytorch.org/blog/training-using-float8-fsdp2/ · Float8 + FSDP2](https://pytorch.org/blog/training-using-float8-fsdp2/)
- Effect: float8 all-gather adds ~5% on top of the compute FP8 gain (H100 128-512 GPUs)
- Pitfalls: tensorwise scales, attention kept in bf16
- Use in training: halves FSDP communication volume.

### copy-engine-collective-matmul-decompose — Async TP: split all-gather+matmul into per-peer piece matmuls, with transfers through SymmetricMemory + cudaMemcpyAsync (copy engine, 0 SMs), and two streams alternating to offset the wave-quantization loss

- Category `communication-overlap`, Bottleneck communication, gpu-idle
- Evidence: [https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487 · Async TP](https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487)
- Effect: Llama3 8B forward ~29%, 70B ~20%, end to end ~8% (64 H100, NVSwitch, within a node)
- Pitfalls: pays off only for large matmuls, within a node only
- Use in training: hide TP communication without taking SMs.

## Notes

- MetaP (per-layer LR and initialization scale settings) is named only in the Llama 4 blog, with no details.
