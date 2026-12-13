# Compress weights to k-means palette (LUT) + nbit indices, with per-group palettes (`weight-palettization-lut`)

- Category: `quantization`
- Bottleneck: `memory-bandwidth`, `memory-capacity`
- Repositories: 2

Also known as: Compress weights to a k-means palette (LUT) + nbit indices, with per-group palettes / Provides both in-training (DKM) and post-training palettization, per-group LUTs

## Cases

### [apple-aiml-research/ml-stable-diffusion](../../analyses/apple-aiml-research__ml-stable-diffusion.md)

- Evidence: [python_coreml_stable_diffusion/mixed_bit_compression_pre_analysis.py · fake_palettize](https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/mixed_bit_compression_pre_analysis.py)
- Effect: claim: Compressed weights are read faster from memory, cutting latency of bandwidth-bound layers (iOS 17 JIT decompression); source: README.md; conditions: ANE, iOS 17/macOS 14, runtime just-in-time decompression
- Use in training: Palettize deployed policy weights to speed up memory-bandwidth-bound layers
- Pitfalls: Below 6 bits needs fine-tuning or MBP (README recommends at least 6 bits)

```
lut, indices = _get_kmeans_lookup_table_and_weight(nbits, val)
module.weight.data = torch.from_numpy(lut[indices]).reshape(val.shape).to(dtype)
# if out_ngroups > 1, separate LUT per output-channel group
```

### [apple/coremltools](../../analyses/apple__coremltools.md)

- Evidence: [coremltools/optimize/torch/palettization/palettizer.py · DKMPalettizer](https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/optimize/torch/palettization/palettizer.py), [coremltools/optimize/torch/palettization/post_training_palettization.py · PostTrainingPalettizer](https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/optimize/torch/palettization/post_training_palettization.py)
- Use in training: Learn palette compression jointly with differentiable k-means at the end of policy training
- Pitfalls: Low bits (<4) need in-training palettization (DKM) (same as ml-stable-diffusion README recommendation)

