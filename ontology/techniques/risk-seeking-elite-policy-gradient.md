# Policy gradient on only the top risk_factor quantile of the batch (risk-seeking PG) (`risk-seeking-elite-policy-gradient`)

- Category: `optimizer-design`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Policy gradient with only the elites in the top risk_factor quantile of the batch (risk-seeking PG)

## Cases

### [WassimTenachi/PhySO](../../analyses/WassimTenachi__PhySO.md)

- Evidence: [physo/learn/learn.py · learner](https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/learn/learn.py)
- Use in training: In search-type RL that looks for one optimum (design, expression search), use only top-quantile samples to cut gradient variance and cost.
- Pitfalls: The objective aims at best rather than worst performance - differs from mean-reward optimization

```
n_keep = int(risk_factor*batch_size)
keep    = R.argsort()[::-1][0:n_keep].copy()
actions_array_train = actions_array [:, keep]
R_train = torch.tensor(R[keep], requires_grad=False)
```

