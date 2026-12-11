# 가중치를 커널 fragment·텐서코어 레지스터 순서로 미리 재배치해 저장 (`offline-weight-repack`)

- 분류: `memory-layout`
- 병목: `instruction-throughput`, `latency-bound`, `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 3개 · 씨앗 목록에 없는 새 기법

다른 이름: float MVE 경로는 상수 가중치를 NTxN 묶음 배치로 오프라인 재배치해 gather 접근 제거 / 가중치 재배치·Winograd 변환을 추론 전(create_pipeline) 한 번만 / 가중치를 커널 fragment·텐서코어 레지스터 순서로 미리 재배치해 저장

## 사례

### [ARM-software/CMSIS-NN](../../analyses/ARM-software__CMSIS-NN.md)

- 근거: [README.md · Experimental Float API (arm_nn_weight_format_flt)](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/README.md)
- 학습에 쓰는 법: 배포 정책 가중치를 대상 커널의 읽기 순서로 내보낸다

```
MVE performance is generally better when constant weights are provided in the
packed NTxN layout instead of the standard NT x T layout. This avoids the
gather-heavy RHS access pattern
```

### [Tencent/ncnn](../../analyses/Tencent__ncnn.md)

- 근거: [src/layer/arm/convolution_arm.cpp · Convolution_arm::create_pipeline](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/layer/arm/convolution_arm.cpp)
- 학습에 쓰는 법: 추론 전용 정책 배포 시 가중치를 마이크로커널 순서로 미리 배치해 매 스텝 재배치 비용 제거
- 함정: 변환된 가중치는 메모리를 더 씀(Winograd 6x6 타일은 원본 3x3의 4배) — lightmode로 원본 해제

```
if (opt.use_winograd63_convolution && (num_input <= 128 && num_output <= 128))
    conv3x3s1_winograd63_transform_kernel(weight_data, weight_winograd63_data, num_input, num_output, opt);
...
convolution_im2col_gemm_transform_kernel(weight_data, weight_sgemm_data, ...);
```

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [csrc/quantization/marlin/gptq_marlin_repack.cu · gptq_marlin_repack](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/gptq_marlin_repack.cu), [csrc/quantization/marlin/awq_marlin_repack.cu · awq_marlin_repack](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/awq_marlin_repack.cu)
- 학습에 쓰는 법: 추론 전용 가중치는 로드 시 한 번 재배치해 매 스텝 셔플 비용을 없앤다
- 함정: 재배치 형식이 커널 타일 크기에 묶여서 타일을 바꾸면 체크포인트를 다시 변환해야 한다

