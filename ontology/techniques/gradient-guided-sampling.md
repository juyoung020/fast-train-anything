# Apply constraint-energy gradients to the x0 prediction at each reverse diffusion step (conditioning without classifier retraining) (`gradient-guided-sampling`)

- Category: `gradient-based`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Apply constraint-energy gradients to the x0 prediction at every reverse-diffusion step (conditioning without classifier or retraining)

## Cases

### [kfxw/DiffGeo](../../analyses/kfxw__DiffGeo.md)

- Evidence: [src/diffgeo/diffusion.py · sample_loop (guidance_fn, torch.autograd.grad)](https://github.com/kfxw/DiffGeo/blob/0da3def480a64ef67d1676fe04f19ab08f9b7153/src/diffgeo/diffusion.py)
- Use in training: Instead of retraining the generator per target condition, pull samples with a differentiable constraint loss at sampling time.
- Pitfalls: Each guidance step adds one more model forward+backward, so sampling cost is roughly 2x or more (estimate).

```
guided_x = x.detach().requires_grad_(True)
pred_x0 = model(guided_x, t)
energy = guidance_fn(pred_x0)
grad = torch.autograd.grad(energy.sum(), guided_x)[0]
x = (guided_x - guidance_scale * schedule.betas[step] * grad).detach()
```

