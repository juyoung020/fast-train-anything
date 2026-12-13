# Shrink components where update and gradient signs differ (Cautious); weight decay only on matching signs (`cautious-update-mask`)

- Category: `optimizer-design`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Shrink components whose update sign differs from the gradient (Cautious); weight decay only when signs match too

## Cases

### [lucidrains/lion-pytorch](../../analyses/lucidrains__lion-pytorch.md)

- Evidence: [lion_pytorch/cautious_lion.py · CautiousLion.step](https://github.com/lucidrains/lion-pytorch/blob/e9fbcfa59d126097433838e255e1468b55567658/lion_pytorch/cautious_lion.py)
- Use in training: Reduce oscillation by damping components where momentum pushes against the current gradient (can be added to any momentum optimizer).

```
align_mask = (update * grad) > 0
scale = torch.where(align_mask, torch.ones_like(grad), cautious_factor)
wd_mask = (update * p > 0).float() if cautious_wd else 1.
```

