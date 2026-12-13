# THUDM/slime — large-scale MoE RL (Megatron + SGLang)

## Overview
The GLM team's RL framework. The documents (docs/en/blogs/release_v0.1.0.md, docs/en/advanced/*) are among the best sources on "how to think about RL system performance".

## Speed claims
| Claim | Condition |
|---|---|
| Single-sample decoding <10 → 60–70 tok/s | GLM4.5 355B-A32B, fp8+DeepEP+MTP |
| Megatron residual memory 15–18GB → 3–5GB, mem_fraction 0.7–0.8 | VMM offload + NCCL offload |
| bf16 weight synchronization 48s (100s including fp8 quantization) | GLM4.5 355B |

## Key insight
"Inference compute can be increased, but inference latency cannot": decoding the longest sample is the upper bound of an RL iteration. So (1) reduce the decoding latency itself (fp8, DeepEP low-latency, speculative decoding), and (2) split experiments to run in parallel on the minimum number of GPUs where the KV cache does not overflow (if it overflows, preemption and re-prefill make a 64k response cost 96k).

## Techniques
- **vmm-ldpreload-gpu-offload**: exploiting the fact that training and inference are separate processes, only cudaMalloc/cudaFree of the training process are replaced via LD_PRELOAD with VMM (virtual addresses kept, physical memory released). The caching allocator stays as is, so there is no fragmentation. Incompatible with cudaIPC.
- **reloadable-nccl-group**: NCCL buffers (>10GB with MoE multiple groups) are discarded with destroy_process_group and recreated.
- **Megatron CPU Adam**: training takes 18x+ the memory of the parameters.
- **Oversampled partial rollout**: over-sampling 16 / target 8; once completed groups fill up, the rest are stopped and their prefixes saved. The action distribution of mixed-version responses is a per-token product → per-token IS ratio.
- **Distributed fully asynchronous (straw)**: per-node CPU producers, a global batch collector, backpressure through a completed-prefetch cap, and admission stopped only when weights are published.
- **Bit reproducibility**: SGLang deterministic inference + Megatron deterministic + NCCL_ALGO=Ring + CUBLAS_WORKSPACE_CONFIG.

## Verification and measurement
Strict checks such as kl in Dense and MoE CI, and monitoring of perf/longest_sample_tokens_per_sec.

## Anti-patterns
The assumption that adding GPUs makes RL faster. Replacing the whole allocator with CUDAPluggableAllocator (fragmentation OOM).

## Sources
- https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/blogs/release_v0.1.0.md
- https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/advanced/rollout-scheduling.md
- https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/advanced/reproducibility.md
- https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/advanced/speculative-decoding.md
