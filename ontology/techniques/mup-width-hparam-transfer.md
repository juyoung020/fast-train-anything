# μP: scale matrix lr by 1/width, output-layer input by 1/width, attention by 1/d via width_mult so small-model HPO transfers to large models (`mup-width-hparam-transfer`)

- Category: `hyperparameter-optimization`
- Bottleneck: `developer-time`, `wallclock-eval-cost`
- Repositories: 1

Also known as: muP - correct matrix lr by 1/width, output-layer input by 1/width and attention by 1/d with the width multiplier (width_mult) to transplant small-model HPO results to large models

## Cases

### [microsoft/mup](../../analyses/microsoft__mup.md)

- Evidence: [mup/optim.py · MuAdam](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/optim.py), [mup/layer.py · MuReadout.forward](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/layer.py), [README.md · attention_scores = query @ key.T * 8 / d](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/README.md)
- Use in training: When scaling up policy-network and world-model size, do not repeat HPO on the large model - reuse the lr and initialization multipliers found at small width.
- Pitfalls: set_base_shapes(model, base, delta=delta) is mandatory - the delta model must differ from base in every width dimension to be changed (d_ffn, nhead, dhead, etc.) so the 'infinite' dimensions are recognized
- Pitfalls: For Adam-family, matrix lr /= width_mult; for SGD-family, vector lr *= width_mult and matrix lr /= the fan_in/fan_out ratio - the rule differs by optimizer family
- Pitfalls: Decoupled-wd optimizers skip the wd scaling with decoupled_wd=True
- Pitfalls: _rescale_parameters is not idempotent - use rescale_params=False when calling set_base_shapes again on a model loaded from a checkpoint
- Pitfalls: Attention 1/d (8/d is compatible with 1/sqrt(d) at d=64)

```
if p.infshape.ninf() == 2:
    matrix_like_p[p.infshape.width_mult()]['params'].append(p)
for width_mult, group in matrix_like_p.items():
    group['lr'] /= width_mult
    if not decoupled_wd: group['weight_decay'] *= width_mult
# MuReadout: super().forward(self.output_mult * x / self.width_mult())
```

