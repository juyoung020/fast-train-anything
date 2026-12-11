# 보정 데이터 기울기 제곱(Fisher 근사)으로 가중치 민감도를 재 가중 k-means 팔레트(LUT) 생성 (`sensitivity-weighted-kmeans-palettization`)

- 분류: `quantization`
- 병목: `correctness-risk`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [apple/coremltools](../../analyses/apple__coremltools.md)

- 근거: [coremltools/optimize/torch/palettization/sensitive_k_means.py · SKMPalettizer / _compute_sensitivity_impl_single_worker](https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/optimize/torch/palettization/sensitive_k_means.py), [coremltools/optimize/torch/palettization/_efficient_kmeans.py · _EfficientKMeans](https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/optimize/torch/palettization/_efficient_kmeans.py)
- 학습에 쓰는 법: 정책 압축 시 행동 손실 기울기 제곱으로 중요한 가중치를 보존하는 가중 k-means
- 함정: 민감도 계산에 역전파가 필요 — 큰 모델은 다중 워커 경로(_compute_sensitivity_impl_multiple_workers)

```
with self._register_grad_square_hooks(self._model):
    ... loss_fn(model, data).backward()
sensitivity_dict[name] = -param.grad.cpu()
# weighted k-means moves the clusters closer to the sensitive weight values
```

