# Approximate aero coefficient lookup tables (~44) with a small ReLU MLP evaluated as batched GEMM (`learned-table-surrogate-mlp`)

- Category: `model-reduction`
- Bottleneck: `branch-divergence`, `uncoalesced-access`
- Repositories: 1

Also known as: Approximate aerodynamic-coefficient lookup tables (about 44) with a small ReLU MLP and evaluate with batch GEMM

## Cases

### [xuecy22/NeuralPlane](../../analyses/xuecy22__NeuralPlane.md)

- Evidence: [envs/models/F16/hifi_F16_AeroData.py · MLP / hifi_F16 (Cx.pth, Cz.pth, Cm.pth ...)](https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/models/F16/hifi_F16_AeroData.py)
- Use in training: Multi-dimensional table interpolation (branching, irregular memory access) can be replaced with a GPU-friendly MLP, but always pair it with trajectory-comparison validation.
- Pitfalls: Validation is only R^2 against the tables (test_model.py) - no trajectory-level comparison
- Pitfalls: Extrapolation behavior outside the table range differs from the original tables (inferred)

```
for hidden in hidden_list:
    layers.append(nn.Linear(lastv, hidden))
    layers.append(nn.ReLU())
```

