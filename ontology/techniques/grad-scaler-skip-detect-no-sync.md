# Detect skipped steps via GradScaler scale decrease (get_scale before the first step does no sync) (`grad-scaler-skip-detect-no-sync`)

- Category: `low-precision-training`
- Bottleneck: `host-sync`
- Repositories: 1

Also known as: Detect skipped steps via GradScaler scale decrease (get_scale before the first step has no sync)

## Cases

### [Denys88/rl_games](../../analyses/Denys88__rl_games.md)

- Evidence: [rl_games/common/a2c_common.py · self.step_skipped = scale < self._last_scale](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/common/a2c_common.py)
- Use in training: In fp16 training, keep inf-skipped updates out of schedules
- Pitfalls: LR scheduler and KL adaptation do not advance on skipped steps

```
scale = self.scaler.get_scale()
self.step_skipped = scale < self._last_scale
```

