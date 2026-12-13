# Partial eigensolves for only the needed modes (subset_by_index/value) (`partial-eigensolve-subset`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Partial eigensolve for only the needed modes (subset_by_index/value)

## Cases

### [sandialabs/sdynpy](../../analyses/sandialabs__sdynpy.md)

- Evidence: [src/sdynpy/core/sdynpy_system.py · System.eigensolution (eigh(..., subset_by_index, subset_by_value))](https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/core/sdynpy_system.py)
- Use in training: Compute only modes below a maximum frequency to reduce precomputation for modal-coordinate sims.

```
lam, phi = eigh(self.K, self.M, subset_by_index=num_modes, subset_by_value=maximum_frequency)
```

