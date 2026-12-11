# K 에서 시퀀스 평균을 빼 이상치(채널 편향)를 제거한 뒤 INT8 양자화 — softmax 의 행 이동 불변성으로 결과 동일, LSE 만 보정 (`smooth-k-int8-attention`)

- 분류: `quantization`
- 병목: `numerical-drift`, `tensor-core-underuse`
- 사용 저장소: 1개

## 사례

### [thu-ml/SageAttention](../../analyses/thu-ml__SageAttention.md)

- 근거: [sageattention/core.py · sageattn_qk_int8_pv_fp16_triton (smooth_k, km = k.mean)](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py)
- 학습에 쓰는 법: 저정밀 행렬곱 전에 결과를 바꾸지 않는 이동(평균 빼기)으로 동적 범위를 줄여 양자화 오차 감소
- 함정: 평균 계산이 약간의 오버헤드(문서) — 양자화 커널에 융합해야 이득

```
if smooth_k:
    km = k.mean(dim=seq_dim, keepdim=True)
...
return o, lse / 1.44269504 + lse_correction * sm_scale if smooth_k else lse / 1.44269504
```

