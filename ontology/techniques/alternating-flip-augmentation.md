# Instead of random flips: random on first epoch, then flip everything on odd epochs (alternating flip) (`alternating-flip-augmentation`)

- Category: `preprocessing-reduction`
- Bottleneck: `preprocessing-cost`, `sample-efficiency`
- Repositories: 1

Also known as: Instead of random flips, random in the first epoch then flip everything on odd epochs (alternating flip)

## Cases

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- Evidence: [airbench94_muon.py · CifarLoader.__iter__](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- Use in training: Two consecutive epochs see exactly opposite orientations, increasing augmentation diversity while removing RNG/mask cost.

```
if self.epoch % 2 == 1: images = images.flip(-1)
```

