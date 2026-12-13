# Small proxy model selects the top half of batch losses for large-model training (proxy backprops only 1 in 4 steps) (`proxy-model-hard-example-selection`)

- Category: `preprocessing-reduction`
- Bottleneck: `compute-bound`, `sample-efficiency`
- Repositories: 1

Also known as: Train the big model only on the top half of batch loss chosen by a small proxy model (proxy backprops only every 4th step)

## Cases

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- Evidence: [airbench96_faster.py · train_proxy](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench96_faster.py)
- Effect: claim: 96% 34.7s (legacy) → 27.3s; source: README.md; conditions: A100, proxy width 32/64/64 depth 2
- Use in training: Cut compute by feeding the big model only informative samples from replay buffers/datasets based on a cheap model's loss (proxy-model version of prioritized sampling).
- Pitfalls: masks are prebuilt in the proxy run and consumed in order during big-model training — data order seed must match

```
if current_steps % 4 == 0:   # Skip every other backward pass
    mask[loss1.argsort()[-hyp['opt']['batch_size_masked']:]] = True
    loss = (loss1 * mask.float()).sum(); loss.backward(); optimizer.step()
else:
    with torch.no_grad(): ... mask[loss1.argsort()[-512:]] = True
```

