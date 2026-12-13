# NVIDIA-NeMo/Megatron-Bridge — Megatron Core recipes + performance tuning guide

## Overview
Repository that NeMo LLM training moved into. The code is a Megatron Core wrapper, and the key asset is `docs/performance-guide.md` (800 lines): the practical tuning order.

## Speed claims
FP8 (Linear only) is usually 1.2~1.5x over BF16 (docs/performance-guide.md). Per-model throughput is in docs/performance-summary.md.

## Techniques (in guide order)
1. **Causes when the FP8 gain is small**: host-bound (small kernels), low share of Linear. Overhead grows with smaller quantization blocks (MXFP8 1×32).
2. **Communication overlap**: overlap_param_gather/grad_reduce; with PP+VPP, DP communication overlaps with several micro-batches. TP userbuffer overlap: communication SMs default to 16, GEMM-RS split into 4, `CUDA_DEVICE_MAX_CONNECTIONS=1`. CP: p2p (fully overlapped) / a2a (cannot overlap) / a2a+p2p (large CP).
3. **Communication precision**: BF16 gradient reduce, FP8 parameter gather. Be careful with BF16 on rings with DP≥128.
4. **Host overhead and jitter**: increase micro-batches and cut unnecessary TP/CP → align manual GC → CUDA Graph (static shape) → numactl CPU/memory binding.
5. **Memory**: activation CPU offload, `TORCH_NCCL_AVOID_RECORD_STREAMS=1`, `NCCL_NVLS_ENABLE=0`.
6. **Sequence packing**: removes padding FLOPs and DP stragglers.
7. **Data loader initialization**: fast_cache_load (skips existence checks and rank barriers), defer_npy_index_mmap, multithreaded cache build.
8. **GPU clock**: vboost.

## Anti-patterns
One environment variable can silently break overlap; startup barriers across ranks and file checks waste minutes.

## Use in training
"If FP8 or kernel optimization does not help, start with host-bound": a checklist that can be used as is for the RL training tuning order.

## Sources
- https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md
- https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/src/megatron/bridge/training/comm_overlap.py
