# Concatenate q/k/v and gate/up projections reading the same input along the output axis into one wide Linear (`fused-parallel-projection`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-bandwidth`
- Repositories: 1

Also known as: Merge q/k/v and gate/up projections reading the same input into one wide Linear concatenated along the output axis

## Cases

### [google-ai-edge/litert-torch](../../analyses/google-ai-edge__litert-torch.md)

- Evidence: [litert_torch/generative/export_hf/core/fused_linear.py · FusibleLinear / FusionNotSupportedError](https://github.com/google-ai-edge/litert-torch/blob/fa6b3d3f4f342a3fa0d1accf4f3ced47e47adbfe/litert_torch/generative/export_hf/core/fused_linear.py)
- Use in training: Fuse multiple Linears reading the same features (e.g. policy and value heads) into a single GEMM
- Pitfalls: Pre-quantized layers must implement fuse_linear_modules themselves, otherwise an exception with a hint to the disable flag

```
Model patches fuse projections that read the same input into one wider
projection along the output dimension.
FUSE_QKV_FLAGS = "--fuse_qkv=False --use_qkv_norm_rope_composite=False"
```

