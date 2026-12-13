# Declare the calibration/inference preprocessing chain (resize, div 255, BGR2RGB, transpose, expandDim) in the compile config (`preprocess-normalize-in-model`)

- Category: `preprocessing-reduction`
- Bottleneck: `correctness-risk`, `memory-bandwidth`, `preprocessing-cost`
- Repositories: 2

Also known as: Fold input normalization (mean/std) and channel-order conversion into the model's first op so the NPU takes raw uint8 images directly

## Cases

### [DEEPX-AI/dx-compiler](../../analyses/DEEPX-AI__dx-compiler.md)

- Evidence: [.deepx/toolsets/config-schema.md · default_loader.preprocessings](https://github.com/DEEPX-AI/dx-compiler/blob/3213281dc77030eeaf4d9d12c058d303a1c7ac05/.deepx/toolsets/config-schema.md)
- Use in training: Declare policy observation preprocessing in one place so calibration, inference and training use the same chain
- Pitfalls: If calibration and runtime preprocessing differ, quantization ranges are wrong and accuracy collapses
- Pitfalls: Even NHWC models hit an obscure compile error if the final expandDim is omitted

```
"preprocessings": [
  {"resize": {"width": 640, "height": 640}},
  {"div": {"x": 255}},
  {"convertColor": {"form": "BGR2RGB"}},
  {"transpose": {"axis": [2, 0, 1]}},
  {"expandDim": {"axis": 0}}
]
```

### [airockchip/rknn-toolkit2](../../analyses/airockchip__rknn-toolkit2.md)

- Evidence: [rknn-toolkit2/examples/functions/hybrid_quant/step1.py · rknn.config(mean_values, std_values)](https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknn-toolkit2/examples/functions/hybrid_quant/step1.py), [rknn-toolkit2/examples/functions/multi_batch/test.py · rknn.config(quant_img_RGB2BGR=True)](https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknn-toolkit2/examples/functions/multi_batch/test.py)
- Use in training: Fold camera observation normalization into the policy graph's first layer (or quantization scale) to remove CPU preprocessing
- Pitfalls: Normalizing again in the app causes double normalization; runtime input must be raw uint8

```
# Pre-process config
rknn.config(mean_values=[127.5, 127.5, 127.5], std_values=[127.5, 127.5, 127.5], target_platform='rk3566')
rknn.config(mean_values=[103.94, 116.78, 123.68], std_values=[58.82, 58.82, 58.82], quant_img_RGB2BGR=True, ...)
```

