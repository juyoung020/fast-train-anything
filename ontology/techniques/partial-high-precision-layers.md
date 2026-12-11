# 대부분 int8, 민감한 일부 층(기본 10%)만 int16/fp16으로 남기는 Lite-MP 혼합 정밀 (`partial-high-precision-layers`)

- 분류: `quantization`
- 병목: `correctness-risk`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [qualcomm/ai-hub-models](../../analyses/qualcomm__ai-hub-models.md)

- 근거: [src/qai_hub_models/models/yolov11_det/model.py · get_hub_quantize_options / get_hub_litemp_percentage](https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/model.py)
- 학습에 쓰는 법: 정책 양자화 시 민감한 소수 층만 고정밀로 남기는 비율을 하이퍼파라미터로 둔다
- 함정: w8a8 정확도 하락이 큼(COCO 46.1 -> 37.2, numerics.yaml) — 혼합 정밀이 필요한 이유

```
if precision in {Precision.w8a8_mixed_int16, Precision.w8a16_mixed_int16}:
    options += f" --range_scheme min_max --lite_mp percentage={self.get_hub_litemp_percentage(precision)};override_qtype=int16"
def get_hub_litemp_percentage(self, precision): return 10
```

