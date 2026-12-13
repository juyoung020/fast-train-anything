# deepseek-ai/DeepInfer — DeepSeek production inference framework

## Overview
Production inference for V4.1-Flash (SM100, Ascend 950). Started from a vLLM base, with a C++ scheduler and engine (csrc/engine), many TileLang kernels, and use of FlashMLA/DeepGEMM/DeepEP/TileKernels/DeepSelect. `doc/inference_deployment_qa.md` is the report of production design numbers.

## Speed and operations numbers (QA document)
| Item | Value |
|---|---|
| EPLB moe_lb | Prefill 1.074 (EP4), 1.045 (EP2), decode 1.090 |
| Whole load balancing | About 80% of the perfectly balanced offline benchmark |
| Variable-length verification | Verification tokens 5→3.2~4.4, +5.4% at 60 concurrent per rank, +11.0% at 96 concurrent, −1.5% at 16 concurrent |
| SWA bounded replay | Nearly half of the total prefill compute |
| KV storage | 3FS about 100 PiB, 10+2 EC, TTL agent 3 days, chat 7 days |
| Parallelism | Prefill EP/DP 2~8 (minimum), decode EP/DP 64~128 (Wide-EP), TP and CP unused |

## Techniques
1. **Zero-overhead scheduler (overlap-cpu-schedule-gpu-forward)**: during GPU forward(N) and sample(N), the CPU does post-process(N−1) → launch_sample(N) → schedule(N+1) → launch_forward(N+1). An in-progress prefill chunk is treated as the cache length, and the last chunk hands the sampled token to the first decode directly as a device input. When confidence is not yet available, the CPU only supplies the total budget, and per-request lengths are written to a pinned buffer by GPU TileLang kernels (cumulative product, global sort, scatter).
2. **Sync-forbidding guard (forbid-cuda-sync-guard)**: `forbid_cuda_sync()` = `torch.cuda.set_sync_debug_mode('error')`. A per-thread stack arbiter prevents leakage even in nested and cross-thread cases (tests pin down the leak scenarios of the old implementation).
3. **Batch-invariant inference (batch-invariant-kernels)** + deterministic sampling with a fixed seq_seed.
4. **Confidence-based variable-length verification (confidence-scheduled-verification)**: a confidence head predicts an acceptance probability per draft token → using the measured throughput curve, only the prefix that maximizes expected effective throughput is verified.
5. **SWA bounded replay (swa-bounded-replay)**: the query at position i sees only max(s, i−127)..i, so only the last 128 tokens are replayed → constant recomputation cost. Hit policy: L1 with the block cache; without SWA, back off one block (128) and recompute. Maximum hit L−134.
6. **Solving chunk size with a cost model (cost-model-solved-chunk-size)**: the quadratic cost(q,c) is solved against a time budget (ns) giving q ≤ 32,768, and the budget is an all-reduce MIN over the DP group. The number of engines is dynamically redistributed across 4 length tiers (<16K/16–64K/64–256K/≥256K). A prefill engine pulls the next batch with its remaining time so preparation overlaps the current step.
7. **Lock-free shared-memory broadcast (lock-free-shm-broadcast-ring)**: `/dev/shm` ring (power of 2) + per-rank `std::atomic<size_t>` cursors, release/acquire, `__builtin_ia32_pause`/`yield` spin.
8. **CUDA Graph buckets (padded-shape-bucket-cudagraph)**: `build_graph_batch_sizes(max, interval)`, captured with padded sequence metadata, with sampling and verification also in the graph. With `MappedHostMemoryTensor`, kernels write directly into UVA pinned host buffers (no D2H copy).
9. **GDR swap-in (gdr-rdma-swap-in)**: H2D of finely split KV blocks is inefficient for the copy engine → saturate PCIe with the RDMA NIC, use no SMs, and overlap with per-layer forward.
10. **Engram host offload (deterministic-address-host-offload)**: sharded along the vocabulary axis (ENP), each rank keeps 1/ENP in host memory (RDMA-registered) and does a one-directional RDMA read at the start of forward.
11. EPLB weight shuffling: intra-node GPU IPC, inter-node NCCL batched P2P, deterministic sender-receiver pairing.
12. FP4: main KV per-16 e4m3, indexer KV and routed experts MXFP4 (per-32 ue8m0).

## Anti-patterns
- CP: up to 5% slower than DP and worsens EP balance. TP: too much communication.
- Mega MoE stalls at EP>32 decode because communication and synchronization costs grow once the memory bottleneck is gone.

## Use in training
RL rollout engine design: asynchronous scheduling, CI with the sync-forbidding guard, and training-inference logprob agreement through batch invariance.

## Sources
- https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md
- https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/tests/test_cuda_sync_guards.py
- https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/csrc/shm_broadcast.cpp
- https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/deepinfer/worker/cuda_graph_runner.py
