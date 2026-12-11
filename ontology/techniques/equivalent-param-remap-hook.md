# 최적화 모듈이 원본 가중치를 그대로 받도록 state_dict 로드 훅으로 파라미터 변환 (`equivalent-param-remap-hook`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [apple-aiml-research/ml-ane-transformers](../../analyses/apple-aiml-research__ml-ane-transformers.md)

- 근거: [ane_transformers/huggingface/distilbert.py · correct_for_bias_scale_order_inversion](https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/huggingface/distilbert.py)
- 학습에 쓰는 법: 학습된 정책을 배포용 재구성 모듈로 옮길 때 로드 훅으로 파라미터를 변환하고 출력 PSNR로 동치 확인
- 함정: weight 가 0에 가까우면 나눗셈이 불안정

```
# torch.nn.LayerNorm and LayerNormANE apply scale and bias terms in opposite orders.
state_dict[prefix + 'bias'] = state_dict[prefix + 'bias'] / state_dict[prefix + 'weight']
```

