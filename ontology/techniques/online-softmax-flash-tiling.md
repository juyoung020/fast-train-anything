# 온라인 softmax(행 최대·합 누적 재스케일) 로 QK^T 를 HBM 에 쓰지 않는 타일 어텐션, exp2+log2e 스케일 (`online-softmax-flash-tiling`)

- 분류: `attention-kernels`
- 병목: `activation-memory`, `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [python/tutorials/06-fused-attention.py · _attn_fwd_inner](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/06-fused-attention.py)
- 학습에 쓰는 법: 긴 시퀀스·큰 관측 토큰의 트랜스포머 정책 학습에서 어텐션 메모리 O(N^2)→O(N)
- 함정: exp 대신 exp2 를 쓰려면 스케일에 log2(e) 를 미리 곱해 FMA 한 번으로 합침
- 함정: 역전파는 logsumexp(M) 를 저장해 P 를 재계산해야 함

```
qk = tl.dot(q, k)
m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
qk = qk * qk_scale - m_ij[:, None]
p = tl.math.exp2(qk)                      # qk_scale = sm_scale * 1.44269504 (1/ln2)
alpha = tl.math.exp2(m_i - m_ij)
acc = acc * alpha[:, None]
acc = tl.dot(p.to(dtype), v, acc)
```

