# 채널 수·옵션에 따라 Winograd F(2,3)/F(4,3)/F(6,3)·im2col-GEMM·직접 합성곱 선택 (`winograd-tile-selection`)

- 분류: `algo-selection`
- 병목: `compute-bound`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Tencent/ncnn](../../analyses/Tencent__ncnn.md)

- 근거: [src/layer/arm/convolution_arm.cpp · Convolution_arm::forward (prefer_winograd23/43/63)](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/layer/arm/convolution_arm.cpp)
- 학습에 쓰는 법: 3x3 합성곱 관측 인코더(이미지 정책)에서 채널 수별로 알고리즘 분기를 두고 정확도 대조
- 함정: 큰 타일(F(6,3))은 곱셈 수는 적지만 변환 상수가 커져 fp16·int8에서 오차가 커짐 — int8 판은 별도 파일
- 함정: 채널이 적으면 변환 비용이 이득보다 커서 직접 합성곱이 낫다(num_input>=8 조건)

```
bool prefer_winograd = (...) && (num_input >= 8 || num_output >= 8);
if (opt.use_winograd_convolution && prefer_winograd && kernel_w == 3 && ... stride_w == 1)
if ((opt.use_sgemm_convolution && prefer_sgemm) || (kernel_w == 1 && kernel_h == 1))
```

