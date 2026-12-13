# Equivalent transform migrating activation outliers into weights via channel scales (folded into preceding LayerNorm, zero runtime cost) (`smoothquant-outlier-migration`)

- Category: `quantization`
- Bottleneck: `compute-bound`, `numerical-drift`
- Repositories: 2

Also known as: Equivalent transform moving activation outliers to the weights via a channel scale (folded into the preceding LayerNorm for zero runtime cost) / SmoothQuant modifier (automatic inference of normalization->Linear mappings, dynamic mappings)

## Cases

### [mit-han-lab/smoothquant](../../analyses/mit-han-lab__smoothquant.md)

- Evidence: [smoothquant/smooth.py · smooth_ln_fcs](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py)
- Effect: claim: Up to 1.56x speedup and 2x memory saving; source: README.md; conditions: FasterTransformer integration, OPT family
- Use in training: Before INT8 inference of policy and value networks, collect per-channel max|X| with calibration rollouts and fold it into the preceding normalization layer
- Pitfalls: q/k/v sharing the same LN must use the maximum of the weight scales together (fcs list)
- Pitfalls: alpha differs per model (per-model alpha in the README table) - larger for heavier outliers
- Pitfalls: Linear layers that do not follow an LN (o_proj, down_proj) have nowhere to fold with this method

```
weight_scales = torch.cat([fc.weight.abs().max(dim=0, keepdim=True)[0] for fc in fcs], dim=0)
weight_scales = weight_scales.max(dim=0)[0].clamp(min=1e-5)
scales = (act_scales.pow(alpha) / weight_scales.pow(1 - alpha)).clamp(min=1e-5)
ln.weight.div_(scales); ln.bias.div_(scales)
for fc in fcs: fc.weight.mul_(scales.view(1, -1))
```

### [vllm-project/llm-compressor](../../analyses/vllm-project__llm-compressor.md)

- Evidence: [src/llmcompressor/modifiers/transform/smoothquant/base.py · SmoothQuantModifier](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/modifiers/transform/smoothquant/base.py)
- Use in training: The same formula as the original SmoothQuant with automatic mapping by model structure

