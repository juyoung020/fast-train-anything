# NVIDIA/cudnn-frontend

- URL: https://github.com/NVIDIA/cudnn-frontend
- commit: `d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3`
- relevance: core

## Overview

cuDNN graph API frontend + open-source CuTe DSL kernels (GEMM+SwiGLU/Amax fusion, MoE grouped GEMM+GLU/quantization/wgrad, SDPA fp8/mxfp8, block-scaled quantization MXFP8 and NVFP4). Includes an API that builds a CUDA graph directly from an execution plan and a deterministic backward mode.

## Techniques

### epilogue-fusion — fuses SwiGLU/sReLU/Amax/quantization into the GEMM epilogue (amax for the next layer's FP8 scale is computed inside the GEMM)

- Category `kernel-fusion`, Bottleneck memory-roundtrip, memory-bandwidth
- Evidence: [python/cudnn/gemm/cutedsl/dense/swiglu · GEMM + SwiGLU](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/python/cudnn/gemm/cutedsl/dense/swiglu)
- Evidence: [python/cudnn/gemm/cutedsl/dense/amax · GEMM + Amax](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/python/cudnn/gemm/cutedsl/dense/amax)
- Use in training: removes the separate pass that reads amax in FP8 training.

### mxfp8-block-scaled-training — block-scaled quantization: MXFP8 uses an E8M0 scale per 32 elements, NVFP4 uses an E4M3 scale per 16 elements + an FP32 global scale; scale=round_up(amax/vmax)

- Category `low-precision-training`, Bottleneck compute-bound, memory-bandwidth
- Evidence: [docs/operations/BlockScaling.md · block_scale_quantize](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/docs/operations/BlockScaling.md)

```
scale = quantize_round_up(amax(vals) / vmax_otype)
output = quantize_round_to_even(vals / scale)
```
- Pitfalls: a block-scale tensor and its transpose have different values, so both must be requantized from high precision
- Use in training: preparing FP8/FP4 training GEMM inputs on Blackwell.

### cuda-graph-capture — builds a CUDA graph directly from an execution plan and reuses it by changing only the pointers with update_cuda_graph

- Category `launch-sync`, Bottleneck launch-overhead
- Evidence: [docs/developer/misc.mdx · Native CUDA Graph API (populate_cuda_graph / update_cuda_graph)](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/docs/developer/misc.mdx)
- Effect: a graph with a user object attached adds about 1-2 us per replay for small graphs (H100, CUDA 13)
- Pitfalls: with CUDNN_CUDA_GRAPH_RETENTION=none, the app must manage the plan lifetime, otherwise stale code is replayed
- Use in training: turns repeated steps in which only addresses change into a graph without recapture.

## Verification

- bit-determinism: test/python/determinism_goldens compares deterministic backward results bit by bit against golden files

## Measurement method

- benchmark/attention_training: 20 iterations, median after discarding the first 5, with a separate chart of the overhead with deterministic_bwd on and off

