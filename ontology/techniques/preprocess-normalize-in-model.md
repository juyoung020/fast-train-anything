# 입력 정규화(mean/std)·채널 순서 변환을 모델 첫 연산에 넣어 NPU가 uint8 원본 이미지를 바로 받게 (`preprocess-normalize-in-model`)

- 분류: `preprocessing-reduction`
- 병목: `correctness-risk`, `memory-bandwidth`, `preprocessing-cost`
- 사용 저장소: 2개

다른 이름: 보정·추론 전처리 체인(resize, div 255, BGR2RGB, transpose, expandDim)을 컴파일 설정에 선언 / 입력 정규화(mean/std)·채널 순서 변환을 모델 첫 연산에 넣어 NPU가 uint8 원본 이미지를 바로 받게

## 사례

### [DEEPX-AI/dx-compiler](../../analyses/DEEPX-AI__dx-compiler.md)

- 근거: [.deepx/toolsets/config-schema.md · default_loader.preprocessings](https://github.com/DEEPX-AI/dx-compiler/blob/3213281dc77030eeaf4d9d12c058d303a1c7ac05/.deepx/toolsets/config-schema.md)
- 학습에 쓰는 법: 정책 관측 전처리를 한 곳에 선언해 보정·추론·학습이 같은 체인을 쓰게
- 함정: 보정 전처리와 런타임 전처리가 다르면 양자화 범위가 틀려 정확도 급락
- 함정: NHWC 모델도 마지막 expandDim 을 빼면 알 수 없는 컴파일 오류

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

- 근거: [rknn-toolkit2/examples/functions/hybrid_quant/step1.py · rknn.config(mean_values, std_values)](https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknn-toolkit2/examples/functions/hybrid_quant/step1.py), [rknn-toolkit2/examples/functions/multi_batch/test.py · rknn.config(quant_img_RGB2BGR=True)](https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknn-toolkit2/examples/functions/multi_batch/test.py)
- 학습에 쓰는 법: 카메라 관측 정규화를 정책 그래프 첫 층(또는 양자화 스케일)에 접어 CPU 전처리 제거
- 함정: 앱 쪽에서 또 정규화하면 이중 정규화 — 런타임 입력은 원본 uint8 이어야 함

```
# Pre-process config
rknn.config(mean_values=[127.5, 127.5, 127.5], std_values=[127.5, 127.5, 127.5], target_platform='rk3566')
rknn.config(mean_values=[103.94, 116.78, 123.68], std_values=[58.82, 58.82, 58.82], quant_img_RGB2BGR=True, ...)
```

