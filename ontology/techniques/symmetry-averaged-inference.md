# Infer mirror-symmetric inputs together and average to enforce invariance structurally (`symmetry-averaged-inference`)

- Category: `model-reduction`
- Bottleneck: `correctness-risk`, `sample-efficiency`
- Repositories: 1

Also known as: Infer the mirror-symmetric input together and average - structurally enforcing the invariant

## Cases

### [peterdsharpe/NeuralFoil](../../analyses/peterdsharpe__NeuralFoil.md)

- Evidence: [neuralfoil/main.py · x_flipped / y_unflipped / y_fused = (y + y_unflipped) / 2](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/neuralfoil/main.py)
- Use in training: Surrogates and policies using symmetric physics (left-right and up-down flips) average the flipped-input result to satisfy the symmetry exactly.
- Pitfalls: Inference cost doubles

```
x_flipped[:, :8] = x[:, 8:16] * -1   # swap upper/lower CST and flip sign
x_flipped[:, 18] = -1 * x[:, 18]     # sin(2a)
y_unflipped[:, 1] = y_flipped[:, 1] * -1  # CL
y_fused = (y + y_unflipped) / 2
```

