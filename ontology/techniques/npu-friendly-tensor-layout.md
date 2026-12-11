# 가속기 선호 배치로 변환 — (B,S,C)를 (B,C,1,S)로, Linear를 1x1 Conv2d로 (`npu-friendly-tensor-layout`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `tensor-core-underuse`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [apple-aiml-research/ml-ane-transformers](../../analyses/apple-aiml-research__ml-ane-transformers.md)

- 근거: [ane_transformers/reference/layer_norm.py · LayerNormANE.forward](https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/reference/layer_norm.py), [ane_transformers/reference/multihead_attention.py · MultiHeadAttention.__init__](https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/reference/multihead_attention.py)
- 학습에 쓰는 법: NPU/모바일 배포용 정책은 학습 때부터 가속기 선호 배치·연산(1x1 conv)으로 정의해 변환 손실을 없앤다
- 함정: ANE는 마지막 축이 64바이트 정렬로 패딩되어 마지막 축이 작으면(예 C가 마지막) 메모리가 크게 부풀음(연구 기사 설명, 추정 근거)
- 함정: LayerNorm을 채널 축(dim=1) 평균으로 직접 구현해야 함

```
# Principle 1: Picking the Right Data Format
# Migrate the data format from BSC to BC1S (most conducive to ANE)
inputs = inputs.transpose(1, 2).unsqueeze(2)
self.q_proj = nn.Conv2d(embed_dim, self.d_qk, 1)
```

