# split-KV 디코딩에서 분할 개수 대신 분할 크기를 고정(예 KV 1000 → 256×3 + 232) (`fixed-split-size-kv-decode`)

- 분류: `attention-kernels`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [thinking-machines-lab/batch_invariant_ops](../../analyses/thinking-machines-lab__batch_invariant_ops.md)

- 근거: [batch_invariant_ops/batch_invariant_ops.py · get_batch_invariant_attention_block_size](https://github.com/thinking-machines-lab/batch_invariant_ops/blob/f22b1fbe534b1fe045080f44a970a441caaf3c4f/batch_invariant_ops/batch_invariant_ops.py), [https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ · Attention / fixed split-size](https://github.com/thinking-machines-lab/batch_invariant_ops/blob/f22b1fbe534b1fe045080f44a970a441caaf3c4f/https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- 학습에 쓰는 법: 결정적 디코딩이 필요한 평가·RL 롤아웃.

