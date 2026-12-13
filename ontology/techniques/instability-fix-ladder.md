# Instability remedy order: raise lr 5-10x to confirm instability → warmup (`instability-fix-ladder`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`, `numerical-drift`
- Repositories: 1

Also known as: Instability remedy order; raise lr 5-10x to confirm instability → warmup (early) → gradient clipping → change optimizer → pre-norm and zero-init residuals → lower lr last

## Cases

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- Evidence: [README.md · Potential fixes for common instability patterns](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md), [README.md · How to apply learning rate warmup](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- Use in training: On early divergence do not cut lr first; use warmup/clipping to tolerate a larger lr and preserve training speed.
- Pitfalls: Norm(x + f(x)) is problematic, use x + f(Norm(x))
- Pitfalls: an optimal lr sitting at the feasibility boundary signals instability; lowering lr is the last resort
- Pitfalls: sweep warmup length against unstable_base_learning_rate scaled up 10x

