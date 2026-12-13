# Update loss weights by EMA of per-term parameter gradient norm ratios (NTK-style) (`gradient-norm-loss-balancing`)

- Category: `training-loop`
- Bottleneck: `ill-conditioning`, `sample-efficiency`
- Repositories: 1

Also known as: Update loss weights as an exponential moving average of the ratio of per-condition-loss parameter-gradient norms (NTK style)

## Cases

### [PINA-org/PINA](../../analyses/PINA-org__PINA.md)

- Evidence: [pina/_src/weighting/ntk_weighting.py · NeuralTangentKernelWeighting.update_weights](https://github.com/PINA-org/PINA/blob/cd5143bcc93e36525a7393e7bc64daedcddf8787/pina/_src/weighting/ntk_weighting.py)
- Use in training: Automatically balance the scale imbalance of RL auxiliary and multi-objective losses by gradient norm
- Pitfalls: One extra backward pass per condition - limit the frequency with update_every_n_epochs

```
grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
norms[condition] = torch.cat([g.flatten() for g in grads if g is not None]).norm()
w = alpha * last + (1 - alpha) * norms[condition] / sum(norms.values())
```

