# verl-project/verl — HybridFlow LLM RL post-training

## Overview
A single Ray controller orchestrates actor/critic/ref/reward workers (FSDP, FSDP2, Megatron, VeOmni) and rollouts (vLLM, SGLang, TRT-LLM). The performance document docs/perf/perf_tuning.rst is very practical, and the code-side essentials are seqlen_balancing.py (batch balancing), checkpoint_engine/ (weight synchronization) and workers/kernel/linear_cross_entropy/ (TileLang and Liger fused kernels).

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| FSDP2: 7% less memory, 1.5% more throughput | perf_tuning.rst | Cites the TorchTitan paper |
| Gradient synchronization during accumulation from M times to 1 | perf_tuning.rst | Numerically identical |

## Techniques
### Batching and balancing
- **Token-budget dynamic micro-batching**: `num_micro_batches = min(num_groups, ceildiv(total_seqlen, max_token_len))`, with the number of micro-batches synchronized across DP ranks (guaranteeing the same number of collectives). The upper bound is at least 2×(prompt+response), and 2x for forward-only.
- **Karmarkar-Karp balancing**: workload = 24576·L + L² (12h²L + 2hL² for 7B, normalized with h=4096). The differencing method (pop two states from a heap and merge them) minimizes the spread of the k-way partition.
- **Padding removal**: first a test comparing padded and unpadded forward passes.

### Communication
- Deferred gradient synchronization during accumulation (no_sync / FSDP2 set_requires_gradient_sync): watch for increased peak memory.
- FSDP forward prefetch (backward prefetch is unsupported because it misbehaves with nested modules).
- VeOmni: intra-node BF16 reduce-scatter + FP32 accumulation (only when measurement shows a gain).

### Memory
- Entropy: [N,V]×7 bytes when computed in full → 2048 chunks, entropy_checkpointing during training.
- Activation offload (synchronous in FSDP, asynchronous in VeOmni with a pinned host cache capped at 4GB).

### Kernel: TileLang linear + cross entropy (sm90/sm100)
- Split the vocabulary across CTAs (num_splits), and within a CTA loop over vocabulary tiles with an online max/sum.
- sm100: **warp specialization**: tx<32 is the TMA producer (`T.tma_copy` → `loaded[stage]`), the next warp of cta0 accumulates in TMEM with `T.tcgen05_gemm(..., use_2cta=True)`, and a ring buffer uses per-stage mbarrier parity (`parity = (step // stages) & 1`). If there are several vocabulary tiles, the number of stages is limited to 2 (waiting for TMEM reuse). L2 locality with `T.use_swizzle(16)`.

### Weight synchronization (checkpoint_engine)
- NCCL: two send and receive buckets (memory 2×bucket), metadata over zmq, payload by NCCL broadcast. A multi-sender topology that spreads once over NVLink and then relays through each peer's NIC.
- sharded_nixl: each training rank WRITEs only its own shard directly to the rollout TP/EP owner, with a bucket-placement cache → in steady state there is no per-tensor metadata exchange.
- Delta synchronization: int32 positions + values, a torch.hash_tensor XOR checksum, and the position blob also resident on the GPU.

### Rollout
- Reduce TP and increase DP replicas, gpu_memory_utilization 0.5–0.7, cudagraph memory cannot be offloaded.
- Mooncake shared-prefix KV: a hard KV reset at every weight update (RL consistency).

## Anti-patterns
Copy-pasting gpu_memory_utilization across engines (different definitions), and balancing that looks only at the sum of lengths (ignoring L²).

## Sources
- https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/perf_tuning.rst
- https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/utils/tensor/seqlen_balancing.py
- https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/workers/kernel/linear_cross_entropy/tilelang/lce_cuda.py
- https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/checkpoint_engine/README.md
- https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/checkpoint_engine/nccl_checkpoint_engine.py
- https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/checkpoint_engine/delta_sync/encode.py
- https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/rollout_kv_offload.md
