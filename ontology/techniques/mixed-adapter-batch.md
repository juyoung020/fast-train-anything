# 한 배치 안에서 샘플별로 다른 어댑터 적용(하위 배치 인덱싱) (`mixed-adapter-batch`)

- 분류: `scheduling-batching`
- 병목: `launch-overhead`, `load-imbalance`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/peft](../../analyses/huggingface__peft.md)

- 근거: [src/peft/tuners/lora/layer.py · LoraLayer._mixed_batch_forward](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/layer.py)
- 학습에 쓰는 법: 여러 정책(어댑터)을 하나의 기반 위에서 동시에 평가·롤아웃할 때 기반 연산을 공유한다
- 함정: 기반층은 전체 배치로 한 번, 어댑터는 고유 어댑터 수만큼 반복 — 어댑터 종류가 많으면 느림

```
result = self.base_layer(x, *args, **kwargs)
for i, active_adapter in enumerate(unique_adapters):
    sub_batch = x[sub_batch_indices_list[i]].to(lora_A.weight.dtype)
    lora_output = lora_B(lora_A(dropout(sub_batch))) * scaling
    result[sub_batch_indices_list[i]] += lora_output.to(torch_result_dtype)
```

