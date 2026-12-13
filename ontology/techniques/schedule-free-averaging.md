# Interpolation and weighted iterate averaging instead of an LR schedule (Schedule-Free): no need to know the final step (`schedule-free-averaging`)

- Category: `optimizer-design`
- Bottleneck: `developer-time`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Interpolation + weighted iterate averaging instead of an LR schedule (Schedule-Free) — no need to know the final step / contrib schedule_free wrapper

## Cases

### [facebookresearch/schedule_free](../../analyses/facebookresearch__schedule_free.md)

- Evidence: [schedulefree/adamw_schedulefree.py · AdamWScheduleFree.step](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamw_schedulefree.py)
- Use in training: In RL/continual learning where total length is hard to fix, get an x that is good whenever you stop, removing schedule search (one HPO dimension).
- Pitfalls: optimizer.train()/eval() must be called alongside model.train()/eval() — evaluate at x, gradients at y. Save checkpoints in eval mode too
- Pitfalls: BatchNorm stats accumulate at y — recompute before eval by forwarding dozens of training batches in eval mode
- Pitfalls: Sensitive to beta — 0.95-0.98 for long runs. Warmup recommended. lr is 10-50x SGD, 1-10x AdamW

```
weight = ((k+1)**r) * (lr_max**weight_lr_power)
weight_sum = group['weight_sum'] = group['weight_sum'] + weight
ckp1 = weight/weight_sum
torch._foreach_lerp_(y, z, weight=ckp1)
torch._foreach_add_(y, grad_normalized, alpha=lr*(beta1*(1-ckp1)-1))
torch._foreach_sub_(z, grad_normalized, alpha=lr)
```

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- Evidence: [optax/contrib/_schedule_free.py · schedule_free](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/contrib/_schedule_free.py)
- Use in training: Remove decay schedules in RL with undetermined training length.

