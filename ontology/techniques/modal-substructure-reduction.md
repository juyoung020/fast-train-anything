# Reduce DOFs with Guyan, Craig-Bampton and modal truncation (`modal-substructure-reduction`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Degree-of-freedom reduction by Guyan, Craig-Bampton and mode truncation

## Cases

### [sandialabs/sdynpy](../../analyses/sandialabs__sdynpy.md)

- Evidence: [src/sdynpy/core/sdynpy_system.py · System.reduce_guyan](https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/core/sdynpy_system.py), [src/sdynpy/core/sdynpy_system.py · System.reduce_craig_bampton](https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/core/sdynpy_system.py)
- Use in training: When putting flexible-body or structural sims into an RL environment, cut step cost with a reduced model keeping only boundary DOFs + a few internal modes.
- Pitfalls: Guyan is a static reduction so loses high-frequency dynamics. For Craig-Bampton the number of fixed-boundary modes decides accuracy

```
T_guyan = np.concatenate((I_a, -np.linalg.solve(K_dd, K_da)), axis=0)
lam, Phi_ii = eigh(K_ii, M_ii, subset_by_index=[0, int(num_fixed_base_modes) - 1])
```

