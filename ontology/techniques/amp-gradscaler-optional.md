# Optional AMP (autocast + GradScaler), unscale before clipping using scaler state (`amp-gradscaler-optional`)

- Category: `precision`
- Bottleneck: `memory-bandwidth`
- Repositories: 1

Also known as: Optional AMP (autocast+GradScaler), unscale before clipping using the scaler state

## Cases

### [meco-group/campd](../../analyses/meco-group__campd.md)

- Evidence: [src/campd/training/base.py · TrainerCfg.use_amp / _maybe_clip_grad](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py)
- Use in training: When turning on AMP for large policy-network training, keep the unscale-before-clipping order.
- Pitfalls: Clipping with scaled gradients is wrong, so unscale_ first

