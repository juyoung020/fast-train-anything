# Build k-means palettes (LUT) weighted by weight sensitivity from squared calibration gradients (Fisher approximation) (`sensitivity-weighted-kmeans-palettization`)

- Category: `quantization`
- Bottleneck: `correctness-risk`, `memory-capacity`
- Repositories: 1

Also known as: Build a k-means palette (LUT) weighted by weight sensitivity from squared calibration-data gradients (Fisher approximation)

## Cases

### [apple/coremltools](../../analyses/apple__coremltools.md)

- Evidence: [coremltools/optimize/torch/palettization/sensitive_k_means.py · SKMPalettizer / _compute_sensitivity_impl_single_worker](https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/optimize/torch/palettization/sensitive_k_means.py), [coremltools/optimize/torch/palettization/_efficient_kmeans.py · _EfficientKMeans](https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/optimize/torch/palettization/_efficient_kmeans.py)
- Use in training: Weighted k-means that preserves important weights by squared action-loss gradients when compressing policies
- Pitfalls: Sensitivity computation needs backprop; large models use the multi-worker path (_compute_sensitivity_impl_multiple_workers)

```
with self._register_grad_square_hooks(self._model):
    ... loss_fn(model, data).backward()
sensitivity_dict[name] = -param.grad.cpu()
# weighted k-means moves the clusters closer to the sensitive weight values
```

