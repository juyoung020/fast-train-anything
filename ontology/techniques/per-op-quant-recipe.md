# Per-operator quantization recipe (embedding int4 per-channel, FC int8 dynamic, Conv weight-only, FC block32 int4 OCTAV) (`per-op-quant-recipe`)

- Category: `quantization`
- Bottleneck: `memory-bandwidth`, `memory-capacity`
- Repositories: 1

Also known as: Recipe combining per-operator-type quantization (embedding int4 per-channel, FC int8 dynamic, Conv weight-only, FC block32 int4 OCTAV)

## Cases

### [google-ai-edge/litert-torch](../../analyses/google-ai-edge__litert-torch.md)

- Evidence: [litert_torch/generative/export_hf/core/quantization.py · _dynamic_wi8_emb4_afp32 / _dynamic_wi4b32_octav_afp32](https://github.com/google-ai-edge/litert-torch/blob/fa6b3d3f4f342a3fa0d1accf4f3ced47e47adbfe/litert_torch/generative/export_hf/core/quantization.py)
- Use in training: Per-layer-type recipe; lower bits for large tables like embedding/output layers, higher bits for sensitive layers
- Pitfalls: Dynamic quantization (fp32 activations) may be unsupported on NPU integer-only paths (inferred)

```
return recipe_lib.dynamic_wi4c_afp32(operation_name=EMBEDDING_LOOKUP) + \
       recipe_lib.dynamic_wi8c_afp32(operation_name=FULLY_CONNECTED)
```

