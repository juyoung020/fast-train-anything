# Pixel rendering composites (index == k) mask x texture per block type, accumulated with lax.scan (`scan-over-classes-mask-composite`)

- Category: `preprocessing-reduction`
- Bottleneck: `branch-divergence`, `preprocessing-cost`
- Repositories: 1

Also known as: Pixel rendering accumulates (index == k) mask x texture per block type with lax.scan

## Cases

### [MichaelTMatthews/Craftax](../../analyses/MichaelTMatthews__Craftax.md)

- Evidence: [craftax/craftax/renderer.py · render_craftax_pixels (_add_block_type_to_pixels, jax.lax.scan(..., jnp.arange(len(BlockType))))](https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/renderer.py)
- Use in training: If pixel observations are needed, render on-device to eliminate CPU preprocessing and transfer; use symbolic observations when possible
- Pitfalls: Compute scales with the number of classes - a single gather (take) may be faster (inferred). Symbolic observations are far cheaper for training

```
def _add_block_type_to_pixels(pixels, block_index):
    return (pixels + textures["full_map_block_textures"][block_index] * (map_pixels_indexes == block_index), None)
map_pixels, _ = jax.lax.scan(_add_block_type_to_pixels, map_pixels, jnp.arange(len(BlockType)))
```

