# 기반 가중치를 얼리고 W + (alpha/r)·B·A 저랭크 어댑터만 학습 (`lora-low-rank-adapter`)

- 분류: `memory-saving`
- 병목: `memory-capacity`, `optimizer-state-memory`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/peft](../../analyses/huggingface__peft.md)

- 근거: [src/peft/tuners/lora/layer.py · Linear.forward](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/layer.py), [src/peft/tuners/lora/layer.py · LoraLayer.update_layer](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/layer.py)
- 학습에 쓰는 법: 큰 정책·가치망 미세조정에서 학습 파라미터를 0.1~1% 로 줄여 Adam 상태·기울기 메모리를 없앤다
- 함정: B 를 0 으로 초기화하므로 학습 시작 시 출력은 기반 모델과 동일
- 함정: 어댑터는 기반보다 높은 정밀도(fp32)로 두는 것이 기본 — 입력을 어댑터 dtype 으로 캐스팅

```
scaling = self.scaling[active_adapter]
x = self._cast_input_dtype(x, lora_A.weight.dtype)
result = result + lora_B(lora_A(dropout(x))) * scaling
```

