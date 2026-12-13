# FlashSAC: after each optimizer step reproject linear layer rows to unit norm and norm layer weights to sqrt(d) (`unit-norm-weight-projection`)

- Category: `optimizer-design`
- Bottleneck: `numerical-drift`, `sample-efficiency`
- Repositories: 1

Also known as: FlashSAC - after each optimizer step, reproject linear-layer rows to unit norm and normalization-layer weights to √d

## Cases

### [Denys88/rl_games](../../analyses/Denys88__rl_games.md)

- Evidence: [rl_games/algos_torch/flash_sac_network.py · project_weights, _unit_rows_, _scale_to_sqrt_dim_](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/algos_torch/flash_sac_network.py)
- Use in training: Prevent weight-norm blowup in large-batch, high-update-ratio SAC to allow larger learning rates

```
def _unit_rows_(weight):
    weight.copy_(F.normalize(weight, dim=-1, eps=_EPS))
```

