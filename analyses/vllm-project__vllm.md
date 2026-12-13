# vllm-project/vllm — LLM serving engine (v1)

## Overview
A serving engine that started with PagedAttention. Now (commit fde35c4) it is consolidated into the single v1 engine, and the scheduler is a single algorithm that "assigns tokens to each request so that num_computed_tokens catches up, with no prefill/decode distinction". Attention is delegated to the FlashAttention, FlashInfer and Triton backends, and the low-level essentials the engine holds itself are **Marlin quantized GEMM**, **custom all-reduce** and element-wise kernels (RMSNorm, cache writes).

## Speed claims
No fixed numeric claims could be confirmed in the README or code (benchmarks are provided as scripts).

## Techniques

### 1. Block KV cache + prefix hash (kv-cache)
- Bottleneck: reserving KV at the maximum length per sequence leaves most of the memory empty → small batches.
- Implementation: `vllm/v1/core/block_pool.py` BlockPool, `kv_cache_utils.py` hash_block_tokens. Block hash = hash(parent hash, block tokens, extra_keys). Blocks with reference count 0 stay in the free queue as LRU eviction candidates, and are revived when a request with the same hash arrives.
- Pitfalls: a non-cryptographic hash (xxhash) has a per-process random seed → cannot be shared across instances. Blocks with identical content are not deduplicated (to keep block ids fixed).
- Use in training: with n responses per prompt as in GRPO, compute the prompt KV only once.

### 2. Continuous batching + chunked prefill (scheduling-batching)
- `scheduler.py` Scheduler.schedule: token_budget = max_num_scheduled_tokens, and long prefills are cut by long_prefill_token_threshold. If blocks run short, the lowest-priority/last request is preempted.
- Use in training: remove tail latency in rollouts with varied lengths.

### 3. Bucketed CUDA Graph (launch-sync)
- `compilation/cuda_graph.py` CUDAGraphWrapper: makes graph entries keyed by batch_descriptor and selects FULL/PIECEWISE mode. CUDAGraphLogging aggregates the token counts before and after padding to show bucket waste.

### 4. Marlin int4 GEMM: register- and shared-memory-level tricks (quantization / async-pipelining)
- **LOP3 magic dequantization** (`csrc/quantization/marlin/dequant.h`):
```cpp
const int EX = 0x64006400;              // attach the fp16 exponent 1024 with an OR
int lo = lop3<(0xf0 & 0xcc) | 0xaa>(q, LO, EX);   // (q & LO) | EX in one instruction
const int SUB = 0x64086408;             // subtract 1024+8 to also absorb the symmetric zero point -8
frag_b[0] = __hsub2(lo, SUB);
frag_b[1] = __hfma2(hi, MUL, ADD);      // for the upper nibble, fold /16 into MUL
```
  For int8, PRMT (`__byte_perm`) pins bytes into the fp32 mantissa position.
- **XOR swizzle**: `transform_a` is (i % delta) ^ (row % 8): the 16B writes and reads of 8 threads do not hit the same bank. Full loop unrolling precomputes the transformed addresses in a register array.
- **cp.async multistage pipeline**: `cp_async_wait<stages-2>()`: because of the register double buffer, the number of concurrent loads is stages-2. The pipeline length is made even so addresses are static.
- **Stripe partitioning**: distribute 3x3 tiles over 5 SMs as "0 1 3 / 0 2 3 / 1 2 4", and only columns where k is split reduce globally in order with `barrier_acquire`/`fence.acq_rel.gpu` locks (fp32 option).
- Weights are rearranged in advance into fragment order with `gptq_marlin_repack.cu`.

### 5. Custom all-reduce (multi-device)
- `csrc/custom_all_reduce.cuh`: reads peer buffers opened via IPC directly and sums them. One stage for 2 GPUs, or (≤4 GPUs & <512KB), or (≤8 GPUs & <256KB); otherwise two stages of reduce-scatter + all-gather. `__launch_bounds__(512,1)`, 36 blocks by default.
- CUDA Graph compatible: during capture only the address of the rank data slot is embedded as an argument, and after capture the IPC handles are gathered to fill the slots.
- The address order is not changed, so the accumulation order is the same on every rank → bit-identical.

### 6. Speculative-decoding rejection sampling (speculative-decoding)
- The Triton kernels in `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` do logit statistics, residual mass and acceptance decisions on the GPU (u < rate, an argmax comparison for greedy).

### 7. Asynchronous output copy and vector loads
- `AsyncOutput`: after copy_stream.wait_stream(main), a non_blocking .to("cpu") + an event.
- `rms_norm_kernel`: vectorize_read_with_alignment (scalar for the aligned head, vector for the rest) + fp32 accumulation + cub::BlockReduce.

## Verification and measurement
- tests/v1/cudagraph/test_cudagraph_dispatch.py, benchmarks/benchmark_batch_invariance.py (batch-invariant bit identity), benchmark_serving.py (TTFT/TPOT).

## Anti-patterns
- Sparse buckets waste padding, so padding statistics are printed separately.

## Sources
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/dequant.h
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/marlin_template.h
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/custom_all_reduce.cuh
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/layernorm_kernels.cu
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/kv_cache_utils.py
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/block_pool.py
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/sched/scheduler.py
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/compilation/cuda_graph.py
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/worker/gpu/async_utils.py
- https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py
