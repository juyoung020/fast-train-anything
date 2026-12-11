# 헤드별 + 쿼리 시퀀스 512 단위 청크 어텐션(SPLIT_EINSUM_V2), 짧으면 v1로 폴백 (`per-head-attention-chunking`)

- 분류: `memory-saving`
- 병목: `cache-miss`, `memory-capacity`
- 사용 저장소: 2개

다른 이름: 다중 헤드 어텐션을 헤드별 einsum으로 쪼개 큰 중간 텐서를 작은 조각으로 / 헤드별 + 쿼리 시퀀스 512 단위 청크 어텐션(SPLIT_EINSUM_V2), 짧으면 v1로 폴백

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

### [apple-aiml-research/ml-stable-diffusion](../../analyses/apple-aiml-research__ml-stable-diffusion.md)

- 근거: [python_coreml_stable_diffusion/attention.py · split_einsum_v2](https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/attention.py)
- 학습에 쓰는 법: 어텐션 중간 행렬(S x S)이 가속기 SRAM을 넘으면 쿼리 축 청크로 나눠 계산
- 함정: GPU에선 약간 느림(docstring "Marginally slower on GPU") — 장치별 어텐션 구현 선택 필요

```
CHUNK_SIZE = 512
num_chunks = query_seq_length // CHUNK_SIZE
if num_chunks == 0:
    return split_einsum(q, k, v, mask, heads, dim_head)
mh_q_chunked = [[h_q[..., c*CHUNK_SIZE:(c+1)*CHUNK_SIZE] for c in range(num_chunks)]
                for h_q in mh_q]
```

