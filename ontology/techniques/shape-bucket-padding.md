# Pad variable-size data to powers of two or multiples of 10 and mask it so jit recompilations grow only logarithmically (`shape-bucket-padding`)

- Category: `jit-compilation`
- Bottleneck: `recompilation`
- Repositories: 1

Also known as: Pad variable-size data to powers of 2 and multiples of 10 and mask it out, keeping jit recompiles logarithmic

## Cases

### [google/vizier](../../analyses/google__vizier.md)

- Evidence: [vizier/pyvizier/converters/padding.py · _padded_dimensions](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/pyvizier/converters/padding.py), [vizier/_src/algorithms/designers/gp_bandit.py · VizierGPBandit (_padding_schedule)](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp_bandit.py)
- Use in training: When jitting growing arrays (observation count, episode length, entity count), limit recompiles to a few via shape buckets.
- Pitfalls: padded feature dims are reset to 0 every step via jnp.where(dimension_is_missing, 0, feat); otherwise the optimizer moves fake dims
- Pitfalls: padded labels must be excluded from GP likelihood via PaddedArray masks

```
elif padding_type == PaddingType.MULTIPLES_OF_10: new_dims.append(int(math.ceil(dim / 10.0)) * 10)
elif padding_type == PaddingType.POWERS_OF_2:     new_dims.append(int(2 ** (math.ceil(math.log(dim, 2)))))
```

