# Two-stage mixed quantization: report per-layer full/solo quantization error (cosine, Euclidean) and keep only high-error layers at high precision (`layerwise-error-hybrid-quant`)

- Category: `quantization`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Two-stage mixed quantization that outputs per-layer entire/single quantization error (cosine, Euclidean) and sets only high-error layers to higher precision

## Cases

### [airockchip/rknn-toolkit2](../../analyses/airockchip__rknn-toolkit2.md)

- Evidence: [rknn-toolkit2/examples/functions/hybrid_quant/step1.py · rknn.hybrid_quantization_step1](https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknn-toolkit2/examples/functions/hybrid_quant/step1.py), [rknn-toolkit2/examples/functions/hybrid_quant/README.md · Expected Results (simulator_error entire / single)](https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknn-toolkit2/examples/functions/hybrid_quant/README.md)
- Use in training: When quantizing a policy, pick layers to keep in high precision from a per-layer cumulative/single cosine error table
- Pitfalls: entire (cumulative) and single errors differ; if single error is small but cumulative is large, an earlier layer is the cause

```
layer_name                     simulator_error
                               entire              single
                               cos      euc        cos      euc
[Clip] .../expanded_conv/depthwise/Relu6:0   0.99951 | 65.269    0.99957 | 61.673
```

