# DoRA 가중치 열 노름을 기울기 그래프에서 떼고 캐시 (`dora-detached-norm-cache`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `compute-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/peft](../../analyses/huggingface__peft.md)

- 근거: [src/peft/tuners/lora/dora.py · DoraLinearLayer.forward](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/dora.py), [src/peft/tuners/lora/dora.py · cache_decorator](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/dora.py)
- 학습에 쓰는 법: 크기·방향 분해 어댑터에서 노름을 상수 취급해 역전파 비용과 메모리를 줄인다(DoRA 논문 4.3절)
- 함정: lora_B.weight @ lora_A.weight 는 FSDP 에서 오류 → 단위행렬을 모듈에 통과시켜 가중치 곱을 얻음
- 함정: base_result 를 재사용하려면 bias 를 빼고 다시 써야 함

```
weight_norm = weight_norm.detach()
mag_norm_scale = (magnitude / weight_norm).view(1, -1)
lora_result = lora_B(lora_A(x))
result_dora = (mag_norm_scale - 1) * base_result + mag_norm_scale * lora_result * scaling
```

