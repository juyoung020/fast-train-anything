# In split-KV decoding fix the split size instead of the split count (e.g. KV 1000 → 256×3 + 232) (`fixed-split-size-kv-decode`)

- Category: `attention-kernels`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: In split-KV decoding, fix the split size instead of the split count (e.g., KV 1000 -> 256x3 + 232)

## Cases

### [thinking-machines-lab/batch_invariant_ops](../../analyses/thinking-machines-lab__batch_invariant_ops.md)

- Evidence: [batch_invariant_ops/batch_invariant_ops.py · get_batch_invariant_attention_block_size](https://github.com/thinking-machines-lab/batch_invariant_ops/blob/f22b1fbe534b1fe045080f44a970a441caaf3c4f/batch_invariant_ops/batch_invariant_ops.py), [https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ · Attention / fixed split-size](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- Use in training: Evaluation and RL rollouts that need deterministic decoding.

