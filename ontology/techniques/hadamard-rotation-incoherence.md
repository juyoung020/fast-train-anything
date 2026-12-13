# Orthogonal (random Hadamard) rotation spreads hidden-state outliers to reduce low-bit quantization error; offline rotations fold into weights, some via online FWHT (`hadamard-rotation-incoherence`)

- Category: `quantization`
- Bottleneck: `compute-bound`, `numerical-drift`
- Repositories: 6

Also known as: A fixed random-sign 16x16 Hadamard only on Wgrad GEMM inputs (shared across all layers) / Flatten outliers with a 16x16 random Hadamard transform before NVFP4 input/gradient quantization (RHT-cast-swizzle kernel fused with quantization) / Rotate W and H on both sides with random sign vectors SU/SV x Hadamard (RHT) for incoherence; inverse is a fast Hadamard at inference / SpinQuant and QuIP rotation modifiers (rotations absorbed after normalization mapping) / Spread hidden-state outliers with an orthogonal (random Hadamard) rotation to cut low-bit quantization error - offline rotations are absorbed into weights, some are online FWHT / Spread outliers with a Hadamard transform before quantizing indexer q/k to FP8

## Cases

### [Cornell-RelaxML/quip-sharp](../../analyses/Cornell-RelaxML__quip-sharp.md)

- Evidence: [lib/algo/quip.py · incoherence_preprocess / RHT_W / RHT_H](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py)
- Use in training: Remove outlier effects via incoherence processing before deploying low-bit policies
- Pitfalls: Optional diagonal rescale of W/H by the 4th root of diag(H)/diag(WᵀW) before rotation (rescale_WH) to reduce proxy loss
- Pitfalls: kron (butterfly) mode as an alternative for non-power-of-2 dimensions

```
SU = (torch.randn(n, device=device).sign() + 1e-5).sign().to(dtype_)
Hr = RHT_H(Hr, SU)
Wr = RHT_W(Wr, SU, SV)
def RHT_W(W, SU, SV): return utils.matmul_hadUt(utils.matmul_hadUt(W.T * SV).T * SU)
```

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- Evidence: [transformer_engine/common/recipe/__init__.py · NVFP4BlockScaling (disable_rht)](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/recipe/__init__.py), [benchmarks/benchmark_rht_cast_swizzle_fusion.py · run_shape](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/benchmarks/benchmark_rht_cast_swizzle_fusion.py)
- Use in training: Even in low-precision training, rotation is nearly free when fused into the quantization kernel

### [deepseek-ai/DeepSeek-V3.2-Exp](../../analyses/deepseek-ai__DeepSeek-V3.2-Exp.md)

- Evidence: [inference/model.py · rotate_activation](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/inference/model.py)
- Use in training: Reduce error by rotating before low-precision score computation.

### [ref/nvidia](../../analyses/ref__nvidia-nvfp4-fp8-megatron-moe.md)

- Evidence: [https://arxiv.org/html/2509.25149v2 · Random Hadamard transform](https://arxiv.org/html/2509.25149v2)
- Use in training: Spread FP4 gradient outliers.

### [spcl/QuaRot](../../analyses/spcl__QuaRot.md)

- Evidence: [fake_quant/rotation_utils.py · rotate_attention_inputs / rotate_mlp_output / get_orthogonal_matrix](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py), [quarot/nn/hadamard.py · OnlineHadamard](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/nn/hadamard.py)
- Use in training: When running a policy network in FP8/INT4 or when activation outliers are a problem in low-precision training, insert an output-invariant orthogonal rotation first
- Pitfalls: For the rotation to commute with normalization, the RMSNorm scale must first be folded into the Linear (fuse_layer_norms) and the LayerNorm mean baked into the Linear (bake_mean_into_linear)
- Pitfalls: Dimensions that are not powers of 2 need a Hadamard K (12, 20, 28, etc.) x 2^n decomposition (get_hadK)
- Pitfalls: The rotation-weight computation is done in float64 to prevent accumulated error

```
W.weight.data = torch.matmul(W_, Q)          # input-side Linear - W Q
W.weight.data = torch.matmul(Q.T, W_)        # output-side Linear - Q^T W (rotating the residual stream)
x = quarot.functional.matmul_hadU_cuda(x, self.had_rem_dim, self.rem_dim)  # online Hadamard
```

### [vllm-project/llm-compressor](../../analyses/vllm-project__llm-compressor.md)

- Evidence: [src/llmcompressor/modifiers/transform/spinquant/base.py · SpinQuantModifier](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/modifiers/transform/spinquant/base.py)
- Use in training: Rotation-based low-bit quantization by recipe combination

