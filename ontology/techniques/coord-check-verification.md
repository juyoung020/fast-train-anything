# Coord check: train a few steps at varying widths and plot per-layer mean activation size (l1) to confirm width independence and catch parameterization bugs (`coord-check-verification`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: coord check - train a few steps while varying width and plot whether the mean activation magnitude (l1) per layer is width-independent to detect parametrization bugs

## Cases

### [microsoft/mup](../../analyses/microsoft__mup.md)

- Evidence: [mup/coord_check.py · get_coord_data](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/coord_check.py), [mup/coord_check.py · _record_coords](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/coord_check.py)
- Use in training: A pre-flight check like a 'gradient check' that catches scaling bugs in minutes before width-scaling experiments.
- Pitfalls: The check must use a larger lr than the real one for blow-up problems to show (README)
- Pitfalls: If the same module is used several times in forward only the last call is recorded - distinguish with nn.Identity

