# 층별 전체/단독 양자화 오차(코사인·유클리드)를 출력하고 오차 큰 층만 고정밀로 지정하는 2단계 혼합 양자화 (`layerwise-error-hybrid-quant`)

- 분류: `quantization`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [airockchip/rknn-toolkit2](../../analyses/airockchip__rknn-toolkit2.md)

- 근거: [rknn-toolkit2/examples/functions/hybrid_quant/step1.py · rknn.hybrid_quantization_step1](https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknn-toolkit2/examples/functions/hybrid_quant/step1.py), [rknn-toolkit2/examples/functions/hybrid_quant/README.md · Expected Results (simulator_error entire / single)](https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknn-toolkit2/examples/functions/hybrid_quant/README.md)
- 학습에 쓰는 법: 정책 양자화 시 층별 누적·단독 코사인 오차표로 고정밀 유지 층을 고른다
- 함정: entire(누적)와 single(단독) 오차가 다름 — 단독 오차가 작아도 누적이 크면 앞 층이 원인

```
layer_name                     simulator_error
                               entire              single
                               cos      euc        cos      euc
[Clip] .../expanded_conv/depthwise/Relu6:0   0.99951 | 65.269    0.99957 | 61.673
```

