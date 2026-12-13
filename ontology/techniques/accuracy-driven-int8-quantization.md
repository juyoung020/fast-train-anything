# Accuracy-criterion autotuned INT8 quantization (Intel Neural Compressor, QDQ) (`accuracy-driven-int8-quantization`)

- Category: `quantization`
- Bottleneck: `compute-bound`, `memory-bandwidth`
- Repositories: 1

Also known as: Accuracy-targeted auto-tuned INT8 quantization (Intel Neural Compressor, QDQ)

## Cases

### [onnx/models](../../analyses/onnx__models.md)

- Evidence: [README.md · Usage - Model quantization](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/README.md)
- Use in training: When shrinking policy inference for submission and edge deployment to INT8, search automatically with an accuracy (win-rate) floor.
- Pitfalls: A result-changing optimization, so it must be judged by an accuracy floor

