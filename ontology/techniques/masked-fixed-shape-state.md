# Variable object/road-point counts as max-size arrays + valid mask (MaskedArray), ops via where (`masked-fixed-shape-state`)

- Category: `memory-layout`
- Bottleneck: `branch-divergence`, `recompilation`
- Repositories: 1

Also known as: Represent a variable number of objects and road points as a max-size array + valid mask (MaskedArray), with operations via where

## Cases

### [waymo-research/waymax](../../analyses/waymo-research__waymax.md)

- Evidence: [waymax/datatypes/array.py · MaskedArray](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/datatypes/array.py)
- Use in training: Fixed shapes even when entity counts differ per scenario -> no recompilation, vmap possible
- Pitfalls: A large padding ratio wastes compute (based on max object count)

```
class MaskedArray:  value: jax.Array; valid: jax.Array
def masked_value(self, fill_value=0.0): ...
```

