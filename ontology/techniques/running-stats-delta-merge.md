# all_reduce only moment deltas since last merge for observation normalization stats across ranks (FP64 buffers) (`running-stats-delta-merge`)

- Category: `multi-device`
- Bottleneck: `communication`, `numerical-drift`
- Repositories: 1

Also known as: Sum only 'moment deltas since last merge' of observation normalization statistics across ranks via all_reduce (FP64 buffer)

## Cases

### [Denys88/rl_games](../../analyses/Denys88__rl_games.md)

- Evidence: [rl_games/common/a2c_common.py · merge_rank_stats, broadcast_rank_stats](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/common/a2c_common.py), [rl_games/algos_torch/running_mean_std.py · RunningMeanStd (float64 buffers)](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/algos_torch/running_mean_std.py)
- Use in training: Use delta merging when syncing normalizers in multi-GPU PPO
- Pitfalls: Merging full running totals each time double-weights shared history so count grows exponentially -> normalization freezes (comment)
- Pitfalls: Reconstructing (var+mean²)·count risks cancellation - needs FP64

```
deltas = [c - p for c, p in zip(cur, prev)]
for t in deltas: all_reduce(t)
m.running_var.copy_((weighted_sq / n - m.running_mean ** 2).clamp_(min=1e-8))
```

