# 다중 헤드 어텐션을 헤드별 einsum으로 쪼개 큰 중간 텐서를 작은 조각으로 (`per-head-attention-chunking`)

- 분류: `memory-saving`
- 병목: `cache-miss`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [apple-aiml-research/ml-ane-transformers](../../analyses/apple-aiml-research__ml-ane-transformers.md)

- 근거: [ane_transformers/reference/multihead_attention.py · MultiHeadAttention._attention_fn](https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/reference/multihead_attention.py)
- 학습에 쓰는 법: 메모리 작은 가속기에서 어텐션 중간 행렬을 헤드 단위로 쪼개 L2/SRAM 안에 머물게
- 함정: 전치는 K에 한 번만 — reshape·transpose가 많으면 ANE에서 복사가 생김

```
# Principle 2: Chunking Large Intermediate Tensors
mh_q = q.split(self.d_qk // self.n_head, dim=1)
# Principle 3: Minimizing Memory Copies
mh_k = k.transpose(1, 3).split(self.d_qk // self.n_head, dim=3)
attn_weights = [torch.einsum('bchq,bkhc->bkhq', [qi, ki]) * self.q_normalize_fact
                for qi, ki in zip(mh_q, mh_k)]
```

