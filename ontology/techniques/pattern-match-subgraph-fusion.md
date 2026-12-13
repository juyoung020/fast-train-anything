# Pattern-match LayerNorm, GELU, Attention, MatMul+Add, Conv+activation subgraphs in the op graph and replace each with one fused kernel (`pattern-match-subgraph-fusion`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-bandwidth`, `memory-roundtrip`
- Repositories: 3

Also known as: Fold Conv+BatchNorm weights by graph pattern matching, and fuse activation, MatMul+Add and Sigmoid*Mul / Graph pattern fusion, e.g. absorbing permute followed by bmm/gemm into a single transposed-layout GEMM / Pattern-match LayerNorm, GELU, Attention, MatMul+Add and Conv+activation subgraphs in the operator graph and replace each with one fused kernel

## Cases

### [facebookincubator/AITemplate](../../analyses/facebookincubator__AITemplate.md)

- Evidence: [python/aitemplate/compiler/transform/fuse_permute_bmm_and_gemm.py · fuse_permute_bmm_and_gemm](https://github.com/facebookincubator/AITemplate/blob/42a765e0b530230bd9e2cd37c03200ac4aace2e8/python/aitemplate/compiler/transform/fuse_permute_bmm_and_gemm.py), [python/aitemplate/compiler/transform/fuse_ops.py · fuse_ops](https://github.com/facebookincubator/AITemplate/blob/42a765e0b530230bd9e2cd37c03200ac4aace2e8/python/aitemplate/compiler/transform/fuse_ops.py)
- Use in training: Turn attention transpose+matmul into one layout-specified GEMM

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- Evidence: [onnxruntime/core/optimizer/layer_norm_fusion.cc · LayerNormFusion::ApplyImpl](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/optimizer/layer_norm_fusion.cc), [onnxruntime/core/optimizer/gelu_fusion.cc · GeluFusion](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/optimizer/gelu_fusion.cc), [onnxruntime/core/optimizer/attention_fusion.cc · AttentionFusion](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/optimizer/attention_fusion.cc)
- Use in training: When exporting a trained policy to ONNX for CPU/edge inference, check the optimization level (ORT_ENABLE_ALL) and the resulting graph
- Pitfalls: If the export method changes and the graph shape differs even slightly, the pattern fails to match and the fusion is silently skipped - save the graph after optimization to check

### [onera/acetone](../../analyses/onera__acetone.md)

- Evidence: [src/acetone_nnet/pattern_matching/patterns/FuseConvBatchNorm.py · alpha = scale[z] / np.sqrt(var[z] + epsilon)](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/pattern_matching/patterns/FuseConvBatchNorm.py), [src/acetone_nnet/pattern_matching/PatternMatcher.py · match](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/pattern_matching/PatternMatcher.py)
- Use in training: Fold normalization layers into the weights and merge activations into the preceding layer to cut intermediate-tensor round trips at inference
- Pitfalls: BN folding changes the floating-point operation order and can break bit-identity with the original (so it is selected via an optimization flag)

```
alpha = scale[z] / np.sqrt(var[z] + epsilon)
weights[z, :, :, :] = alpha * weights[z, :, :, :]
biases[z] = alpha * biases[z] + B
```

