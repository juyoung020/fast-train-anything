# 추론 전 어댑터를 기반 가중치에 병합해 추가 지연 0 (`merge-adapter-for-inference`)

- 분류: `memory-saving`
- 병목: `latency-bound`, `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/peft](../../analyses/huggingface__peft.md)

- 근거: [src/peft/tuners/lora/layer.py · Linear.merge](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/layer.py), [src/peft/tuners/lora/layer.py · Linear.get_delta_weight](https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/layer.py)
- 학습에 쓰는 법: 학습 끝난 정책을 배포·평가 롤아웃에 쓸 때 병합본으로 돌린다
- 함정: CPU 의 bf16/fp16 matmul 이 느려 병합 때만 fp32 로 올렸다 내림
- 함정: safe_merge=True 는 새 텐서에 병합 후 NaN 검사 — 느리지만 기반 가중치 보호
- 함정: 4비트 기반은 역양자화→병합→재양자화로 반올림 오차가 생김

```
cast_to_fp32 = device.type == "cpu" and (dtype == torch.float16 or dtype == torch.bfloat16)
output_tensor = transpose(weight_B @ weight_A, self.fan_in_fan_out)
output_tensor.mul_(self.scaling[adapter])
```

