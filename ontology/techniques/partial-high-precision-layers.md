# Lite-MP mixed precision: mostly int8, keep sensitive layers (default 10%) in int16/fp16 (`partial-high-precision-layers`)

- Category: `quantization`
- Bottleneck: `correctness-risk`, `memory-bandwidth`
- Repositories: 1

Also known as: Lite-MP mixed precision - mostly int8, leaving only a few sensitive layers (default 10%) at int16/fp16

## Cases

### [qualcomm/ai-hub-models](../../analyses/qualcomm__ai-hub-models.md)

- Evidence: [src/qai_hub_models/models/yolov11_det/model.py · get_hub_quantize_options / get_hub_litemp_percentage](https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/model.py)
- Use in training: When quantizing a policy, make the fraction of sensitive layers left at high precision a hyperparameter
- Pitfalls: The w8a8 accuracy drop is large (COCO 46.1 -> 37.2, numerics.yaml) - the reason mixed precision is needed

```
if precision in {Precision.w8a8_mixed_int16, Precision.w8a16_mixed_int16}:
    options += f" --range_scheme min_max --lite_mp percentage={self.get_hub_litemp_percentage(precision)};override_qtype=int16"
def get_hub_litemp_percentage(self, precision): return 10
```

