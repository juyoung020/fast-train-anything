# 학습 중(DKM)·학습 후 팔레트화 둘 다 제공, 그룹별 LUT (`weight-palettization-lut`)

- 분류: `quantization`
- 병목: `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 2개

다른 이름: 가중치를 k-means 팔레트(LUT) + nbit 인덱스로 압축, 그룹별 팔레트 지원 / 학습 중(DKM)·학습 후 팔레트화 둘 다 제공, 그룹별 LUT

## 사례

### [apple-aiml-research/ml-stable-diffusion](../../analyses/apple-aiml-research__ml-stable-diffusion.md)

- 근거: [python_coreml_stable_diffusion/mixed_bit_compression_pre_analysis.py · fake_palettize](https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/mixed_bit_compression_pre_analysis.py)
- 효과: claim: 압축 가중치는 메모리에서 더 빨리 읽혀 대역폭 병목 층의 지연을 줄인다(iOS 17 JIT 해제); source: README.md; conditions: ANE, iOS 17/macOS 14, 런타임 just-in-time 해제
- 학습에 쓰는 법: 배포 정책 가중치를 팔레트로 압축해 메모리 대역폭 병목 층을 빠르게
- 함정: 6비트 미만은 미세조정 또는 MBP 필요(README 권고 최소 6비트)

```
lut, indices = _get_kmeans_lookup_table_and_weight(nbits, val)
module.weight.data = torch.from_numpy(lut[indices]).reshape(val.shape).to(dtype)
# out_ngroups > 1 이면 출력 채널 그룹마다 별도 LUT
```

### [apple/coremltools](../../analyses/apple__coremltools.md)

- 근거: [coremltools/optimize/torch/palettization/palettizer.py · DKMPalettizer](https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/optimize/torch/palettization/palettizer.py), [coremltools/optimize/torch/palettization/post_training_palettization.py · PostTrainingPalettizer](https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/optimize/torch/palettization/post_training_palettization.py)
- 학습에 쓰는 법: 정책 학습 막바지에 미분 가능 k-means로 팔레트 압축을 함께 학습
- 함정: 저비트(<4)는 학습 중 팔레트화(DKM)가 필요(ml-stable-diffusion README 권고와 같음)

