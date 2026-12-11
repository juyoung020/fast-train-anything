# 랭크 안정 스케일링 alpha/sqrt(r) (`rslora-rank-stable-scaling`)

- 분류: `optimizer-design`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/peft](../../analyses/huggingface__peft.md)

- 근거: [src/peft/tuners/lora/layer.py · LoraLayer.update_layer (use_rslora)](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/layer.py)
- 학습에 쓰는 법: 랭크를 바꿔 가며 실험할 때 학습률 재탐색을 줄인다
- 함정: alpha/r 는 랭크를 키우면 업데이트 크기가 줄어 학습률을 다시 맞춰야 함

```
if use_rslora:
    self.scaling[adapter_name] = lora_alpha / math.sqrt(r)
else:
    self.scaling[adapter_name] = lora_alpha / r
```

