# Select per-agent-direction start index via switch and crop the view with dynamic_slice; visibility via scan mask (`pad-dynamic-slice-view`)

- Category: `divergence`
- Bottleneck: `branch-divergence`, `recompilation`
- Repositories: 2

Also known as: Pad the map border by the max view radius and extract a fixed-size view with dynamic_slice, with no boundary branches / Pick per-direction start index via switch and crop the view with dynamic_slice; visibility via scan mask

## Cases

### [MichaelTMatthews/Craftax](../../analyses/MichaelTMatthews__Craftax.md)

- Evidence: [craftax/craftax/renderer.py · render_craftax_symbolic (jnp.pad(..., MAX_OBS_DIM + 2), jax.lax.dynamic_slice(padded_grid, tl_corner, OBS_DIM))](https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/renderer.py)
- Use in training: For grid-environment observations, use padding + dynamic slice instead of bounds checks for static shapes and no branches
- Pitfalls: Inferred: the whole map is padded every step, so memory traffic is high for large maps - carrying the padded map as state could reduce it

```
padded_grid = jnp.pad(map, (MAX_OBS_DIM + 2, MAX_OBS_DIM + 2), constant_values=BlockType.OUT_OF_BOUNDS.value)
tl_corner = state.player_position - obs_dim_array // 2 + MAX_OBS_DIM + 2
map_view = jax.lax.dynamic_slice(padded_grid, tl_corner, OBS_DIM)
```

### [dunnolab/xland-minigrid](../../analyses/dunnolab__xland-minigrid.md)

- Evidence: [src/xminigrid/core/observation.py · crop_field_of_view (jax.lax.switch, jax.lax.dynamic_slice), generate_viz_mask_minigrid](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/core/observation.py)
- Use in training: Grid observations as static-size slice + mask
- Pitfalls: Visibility mask is an H×W double scan (sequential) — costly for large views

```
fov_crop = jax.lax.dynamic_slice(grid, start_indices, (height, width, 2))
fov_grid = jnp.where(mask[..., None], fov_grid, Tiles.EMPTY)
```

