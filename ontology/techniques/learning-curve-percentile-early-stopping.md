# Learning-curve percentile early stopping: after min_progression and min_curves, stop bottom p% trials at equal progress, with patience window and top protection (`learning-curve-percentile-early-stopping`)

- Category: `hyperparameter-optimization`
- Bottleneck: `gpu-idle`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Learning-curve percentile early stopping — after min_progression/min_curves are met, stop bottom p% trials at the same progression, with patience window and top protection

## Cases

### [facebook/Ax](../../analyses/facebook__Ax.md)

- Evidence: [ax/early_stopping/strategies/percentile.py · PercentileEarlyStoppingStrategy._is_harmful](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/strategies/percentile.py), [ax/early_stopping/strategies/stability_gated.py · StabilityGatedEarlyStoppingStrategy](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/strategies/stability_gated.py)
- Use in training: Periodically report RL eval curves and cut the bottom half of configs at the same step, giving freed GPUs to new trials.
- Pitfalls: Progression axis alignment (_prepare_aligned_data) — interpolate to compare when trials report at different steps
- Pitfalls: patience must be <= min_progression (enforced by check)
- Pitfalls: Stability-gate variant: protects top-k and recent best trials, stops only flat curves

