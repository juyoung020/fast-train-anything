# AWQ: grid-search channel scale s = x_mean^r / w_mean^(1-r) over r (default 20 points) (`awq-activation-aware-scale-search`)

- Category: `quantization`
- Bottleneck: `memory-bandwidth`, `numerical-drift`, `wallclock-eval-cost`
- Repositories: 2

Also known as: AWQ - search the channel scale s = x_mean^r / w_mean^(1-r) over an r grid (default 20 points), recomputing the parent module output as Q(W·s)/s for each candidate and choosing the minimum MSE against the FP16 output / Search the input-channel scale s = (mean activation magnitude)^alpha over a 20-step alpha grid, choosing the one that minimizes block-output MSE before/after quantization, and absorb the scale into the preceding LayerNorm/linear layer

## Cases

### [mit-han-lab/llm-awq](../../analyses/mit-han-lab__llm-awq.md)

- Evidence: [awq/quantize/auto_scale.py · auto_scale_block._search_module_scale](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py)
- Use in training: When deploying a policy at low bit width, use activation-aware scales calibrated on the rollout observation distribution (minutes, no backprop)
- Pitfalls: Inference cost is 0 only in structures where the scale can be absorbed into the preceding layer (LayerNorm weight, previous fc)
- Pitfalls: If the calibration data distribution differs from the real one, the scale is off

```
x_max = get_act_scale(x)
n_grid = 20
for ratio in range(n_grid):
    ratio = ratio * 1 / n_grid
    scales = x_max.pow(ratio).clamp(min=1e-4).view(-1)
    scales = scales / (scales.max() * scales.min()).sqrt()
    ...
    loss = (org_out - out).float().pow(2).mean().item()
```

### [vllm-project/llm-compressor](../../analyses/vllm-project__llm-compressor.md)

- Evidence: [src/llmcompressor/modifiers/transform/awq/base.py · AWQModifier._compute_best_scale](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/modifiers/transform/awq/base.py)
- Use in training: Before deploying low-bit weights, choose channel-protecting scales proportional to activation magnitude by actual output error
- Pitfalls: duo_scaling only for per-channel quantization, 'both' splits the grid in half each
- Pitfalls: GQA needs scale compression and expansion to fit the k/v dimension (_expand_scales_for_gqa)
- Pitfalls: Observer statistics must be cleared per candidate so earlier candidates' ranges do not mix (delete_statistics)

```
if use_duo_scaling:
    scales = (x_mean.pow(ratio) / (w_mean.pow(1 - ratio) + 1e-4)).clamp(min=1e-4)
else:
    scales = x_mean.pow(ratio).clamp(min=1e-4).view(-1)
scales = scales / (scales.max() * scales.min()).sqrt()
... int_w_outputs = self._run_samples(mapping.parent)
loss = self._compute_loss(fp16_outputs, int_w_outputs)
```

