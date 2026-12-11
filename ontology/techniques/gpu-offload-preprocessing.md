# 이미지 디코딩·리사이즈·자르기·정규화·증강을 CPU 에서 GPU 연산자로 옮김(혼합 백엔드 디코더) (`gpu-offload-preprocessing`)

- 분류: `preprocessing-reduction`
- 병목: `dataloader-stall`, `gpu-idle`, `preprocessing-cost`
- 사용 저장소: 2개

다른 이름: 마스크 생성(CPU)은 GPU 순전파와 겹치고 적용만 GPU 커널로 — 엔진 통합 시 오버랩 / 이미지 디코딩·리사이즈·자르기·정규화·증강을 CPU 에서 GPU 연산자로 옮김(혼합 백엔드 디코더)

## 사례

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- 근거: [dali/operators/imgcodec/mixed_decoder.cc · mixed 디코더(호스트 허프만 + GPU IDCT·색 변환)](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/operators/imgcodec/mixed_decoder.cc), [dali/kernels/imgproc/resample/bilinear_impl.cuh · LinearHorz_Channels](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/kernels/imgproc/resample/bilinear_impl.cuh), [dali/kernels/slice/slice_flip_normalize_permute_pad_gpu.h · 자르기·뒤집기·정규화·전치·패딩 한 커널](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/kernels/slice/slice_flip_normalize_permute_pad_gpu.h)
- 학습에 쓰는 법: 관측 이미지 전처리(리사이즈·정규화·프레임 스택)는 CPU 대신 GPU 한 커널로 융합해 데이터로더 정체를 없앤다
- 함정: 채널 수를 템플릿 상수(static_channels)로 주면 내부 루프가 언롤됨, 동적이면 일반 루프
- 함정: nvJPEG 혼합 디코더는 자체 스레드를 만들고 항상 고정(affine)

```
for (int c = 0; c < channels; c++) {
  float a = __ldg(&in0[c]);
  float b = __ldg(&in1[c]);
  float tmp = __fmaf_rn(b-a, q, a);    // 선형 보간을 FMA 하나로
  out_row[cx + c] = ConvertSat<Dst>(tmp);
}
```

### [mlc-ai/xgrammar](../../analyses/mlc-ai__xgrammar.md)

- 근거: [python/xgrammar/kernels/apply_token_bitmask_inplace_cuda.py · apply_token_bitmask_inplace_cuda](https://github.com/mlc-ai/xgrammar/blob/e9413e1acf88f24c28e11cc9f31862b8411ae19f/python/xgrammar/kernels/apply_token_bitmask_inplace_cuda.py)
- 학습에 쓰는 법: CPU 쪽 행동 마스크 계산을 다음 순전파와 겹친다
- 함정: 추정: 마스크 생성이 순전파보다 길면 GPU 가 기다린다 — 적응형 캐시로 짧게 유지해야 한다

