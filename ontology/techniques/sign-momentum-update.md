# Sign updates: equal magnitude per component, optimizer state is one momentum (`sign-momentum-update`)

- Category: `optimizer-design`
- Bottleneck: `memory-bandwidth`, `optimizer-state-memory`
- Repositories: 1

Also known as: Update by sign — all components same magnitude, optimizer state is one momentum

## Cases

### [lucidrains/lion-pytorch](../../analyses/lucidrains__lion-pytorch.md)

- Evidence: [lion_pytorch/foreach.py · Lion.step](https://github.com/lucidrains/lion-pytorch/blob/e9fbcfa59d126097433838e255e1468b55567658/lion_pytorch/foreach.py)
- Use in training: Half the optimizer state memory of Adam and less update bandwidth. For large-batch language/vision pretraining.
- Pitfalls: README: lr 3~10x smaller than AdamW, decoupled wd 3~10x larger (keeping effective decay lr*lambda). Change schedule start/peak/end values by the same ratio
- Pitfalls: README anecdotes: recommended only for large batches (64+); negative results reported for RL and unusual architectures
- Pitfalls: If unstable, beta1=0.95, beta2=0.98

```
updates = [t.clone() for t in exp_avgs]
torch._foreach_lerp_(updates, grads, 1. - beta1)
torch._foreach_sign_(updates)
torch._foreach_add_(params, updates, alpha = -lr)
torch._foreach_lerp_(exp_avgs, grads, 1. - beta2)
```

