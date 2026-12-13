# Sparse autodiff + automatic forward/reverse mode selection (`sparse-ad-mode-selection`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Sparse automatic differentiation + automatic forward/reverse selection

## Cases

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- Evidence: [src/archimedes/_core/_autodiff.py · jac](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_autodiff.py), [src/archimedes/_core/_autodiff.py · jvp](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_autodiff.py)
- Use in training: Leave the AD direction for dynamics Jacobians (linearization, EKF) and loss gradients to the framework, and use jvp/vjp without matrices for large ones

```
# Internally, CasADi chooses between forward and reverse mode automatic
# differentiation ... few inputs and many outputs, forward mode is typically preferred.
```

