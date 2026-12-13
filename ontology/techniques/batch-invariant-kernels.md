# Batch-invariant kernels: forbid split-K/stream-K so reduction order does not change with batch size (`batch-invariant-kernels`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `numerical-drift`
- Repositories: 2

Also known as: Batch-invariant kernels - ban split-K/stream-K so the reduction order does not change with batch size, and fix one tile configuration (bf16 128x128x64, GROUP_M 8, 3 stages, 8 warps) for all shapes / Same input gives same output regardless of batch composition (fixed kernel reduction order); deterministic sampling with fixed seq_seed

## Cases

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- Evidence: [tests/models/test_batch_invariant.py · test_batch_invariant](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/tests/models/test_batch_invariant.py), [README.md · DEEPINFER_BATCH_INVARIANT=1](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/README.md)
- Use in training: Reduce logprob mismatch (off-policy error) between rollout and training engines in RL.
- Pitfalls: MTP varlen (variable-length verification) must be off for determinism.

### [thinking-machines-lab/batch_invariant_ops](../../analyses/thinking-machines-lab__batch_invariant_ops.md)

- Evidence: [batch_invariant_ops/batch_invariant_ops.py · matmul_kernel_persistent / matmul_persistent configs / enable_batch_invariant_mode (torch.library.Library('aten','IMPL'))](https://github.com/thinking-machines-lab/batch_invariant_ops/blob/f22b1fbe534b1fe045080f44a970a441caaf3c4f/batch_invariant_ops/batch_invariant_ops.py)
- Effect: claim: About 20% slower than cuBLAS; unique outputs among 1000 completions 80 -> 1; source: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/; conditions: Qwen3-235B, temperature 0
- Use in training: In RL, bit-match sampler and trainer log-probabilities to stay on-policy without importance weights; regression-test reproducibility.
- Pitfalls: RMSNorm breaks if it uses split reduction for small batches
- Pitfalls: Attention must update the KV cache and page table before the kernel

```
_batch_invariant_LIB = torch.library.Library("aten", "IMPL")
_batch_invariant_LIB.impl("aten::mm", mm_batch_invariant, dispatch_key)
for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
```

