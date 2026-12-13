# Compute normalization, flips and reflect padding once in the first epoch and cache; later epochs only crop (`precompute-once-augment-cache`)

- Category: `preprocessing-reduction`
- Bottleneck: `memory-bandwidth`, `preprocessing-cost`
- Repositories: 1

Also known as: Compute normalization, flip and reflect padding once in the first epoch and cache; later epochs only crop

## Cases

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- Evidence: [airbench94_muon.py · CifarLoader.__iter__](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- Use in training: Do deterministic preprocessing once rather than every epoch; only the stochastic part per step.
- Pitfalls: cache memory = dataset × (normalized + padded) — unsuitable for large datasets

```
if self.epoch == 0:
    images = self.proc_images["norm"] = self.normalize(self.images)
    if self.aug.get("flip", False): images = self.proc_images["flip"] = batch_flip_lr(images)
    if pad > 0: self.proc_images["pad"] = F.pad(images, (pad,)*4, "reflect")
```

