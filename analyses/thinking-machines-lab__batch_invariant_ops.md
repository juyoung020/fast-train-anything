# thinking-machines-lab/batch_invariant_ops

- URL: https://github.com/thinking-machines-lab/batch_invariant_ops
- commit: `f22b1fbe534b1fe045080f44a970a441caaf3c4f`
- relevance: core

## Overview

Triton mm/addmm/log_softmax/mean kernels that give bit-identical results regardless of batch size are swapped into aten with torch.library. The basis of vLLM deterministic inference (1 unique out of 1000) and 'true on-policy RL' (sampler-trainer KL 0).

## Speed claims

| Citation | Hardware | Scale | Value |
|---|---|---|---|
| vLLM default 26 / Unoptimized deterministic vLLM 55 / + Improved attention kernel 42 | 1 GPU | Qwen3-8B, 1000 requests, 90-110 output tokens | 42 s |

## Techniques

### batch-invariant-kernels — batch-invariant kernels: ban split-K/stream-K so the reduction order does not change with batch size, and fix one tile configuration (bf16 128x128x64, GROUP_M 8, 3 stages, 8 warps) for all shapes

- Category `verification`, Bottleneck correctness-risk, numerical-drift
- Evidence: [batch_invariant_ops/batch_invariant_ops.py · matmul_kernel_persistent / matmul_persistent configs / enable_batch_invariant_mode (torch.library.Library('aten','IMPL'))](https://github.com/thinking-machines-lab/batch_invariant_ops/blob/f22b1fbe534b1fe045080f44a970a441caaf3c4f/batch_invariant_ops/batch_invariant_ops.py)

```
_batch_invariant_LIB = torch.library.Library("aten", "IMPL")
_batch_invariant_LIB.impl("aten::mm", mm_batch_invariant, dispatch_key)
for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
```
- Effect: about 20% slower than cuBLAS; unique completions out of 1000 from 80 to 1 (Qwen3-235B, temperature 0)
- Pitfalls: RMSNorm breaks if the split reduction for small batches is used
- Pitfalls: attention must update the KV cache and page table before the kernel
- Use in training: in RL, make sampler and trainer log-probabilities bit-identical to stay on-policy without importance weights; reproducibility for regression tests.

### fixed-split-size-kv-decode — in split-KV decoding, fix the split size instead of the number of splits (e.g., KV 1000 → 256×3 + 232)

- Category `attention-kernels`, Bottleneck correctness-risk
- Evidence: [batch_invariant_ops/batch_invariant_ops.py · get_batch_invariant_attention_block_size](https://github.com/thinking-machines-lab/batch_invariant_ops/blob/f22b1fbe534b1fe045080f44a970a441caaf3c4f/batch_invariant_ops/batch_invariant_ops.py)
- Evidence: [https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ · Attention / fixed split-size](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- Use in training: evaluation and RL rollouts that need deterministic decoding.

### persistent-tile-scheduler — a persistent matmul that launches only as many programs as there are SMs and loops over tiles at NUM_SMS strides + a GROUP_M swizzle

- Category `kernel-structure`, Bottleneck launch-overhead, cache-miss
- Evidence: [batch_invariant_ops/batch_invariant_ops.py · _compute_pid / matmul_kernel_persistent](https://github.com/thinking-machines-lab/batch_invariant_ops/blob/f22b1fbe534b1fe045080f44a970a441caaf3c4f/batch_invariant_ops/batch_invariant_ops.py)
- Use in training: fix the tile order to get determinism and L2 reuse together.

## Verification

- bit-determinism: test_batch_invariance.py: whether the difference between mm(a[:1], b) and mm(a, b)[:1] is exactly 0

## Measurement method

- deterministic_vllm_inference.py: the same prompt 1000 times, counting the number of unique outputs

## Anti-patterns

- Blaming only 'concurrency + floating point': the real cause is the batch size that changes with server load (lack of batch invariance) (https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

