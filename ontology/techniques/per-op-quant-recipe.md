# 연산자 종류별로 다른 양자화(임베딩 int4 채널, FC int8 동적, Conv 가중치 전용, FC 블록32 int4 OCTAV) 조합 레시피 (`per-op-quant-recipe`)

- 분류: `quantization`
- 병목: `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [google-ai-edge/litert-torch](../../analyses/google-ai-edge__litert-torch.md)

- 근거: [litert_torch/generative/export_hf/core/quantization.py · _dynamic_wi8_emb4_afp32 / _dynamic_wi4b32_octav_afp32](https://github.com/google-ai-edge/litert-torch/blob/fa6b3d3f4f342a3fa0d1accf4f3ced47e47adbfe/litert_torch/generative/export_hf/core/quantization.py)
- 학습에 쓰는 법: 임베딩·출력층처럼 큰 표는 더 낮은 비트, 민감한 층은 높은 비트로 층 종류별 레시피
- 함정: 동적 양자화(활성 fp32)는 NPU 정수 전용 경로에서 지원 안 될 수 있음(추정)

```
return recipe_lib.dynamic_wi4c_afp32(operation_name=EMBEDDING_LOOKUP) + \
       recipe_lib.dynamic_wi8c_afp32(operation_name=FULLY_CONNECTED)
```

