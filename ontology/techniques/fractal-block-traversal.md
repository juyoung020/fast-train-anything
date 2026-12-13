# Fractal Z/U block traversal when the working set exceeds local cache, Hilbert curve order when it exceeds last-level cache (`fractal-block-traversal`)

- Category: `cache-blocking`
- Bottleneck: `cache-miss`
- Repositories: 1

Also known as: When the working set exceeds local cache, traverse blocks in fractal Z/U order; beyond last-level cache, in Hilbert curve order

## Cases

### [google/ruy](../../analyses/google__ruy.md)

- Evidence: [ruy/block_map.cc · GetTraversalOrder / DecodeTraversalFractalHilbert](https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/block_map.cc)
- Use in training: Traverse 2D tiles (grid sims, large matrices) along space-filling curves so neighboring blocks share cache
- Pitfalls: Linear order is simpler and faster for small problems

```
if (kAnyFractal && (working_set_size > cpu_cache_params.local_cache_size)) {
  if (RUY_OPT(FRACTAL_HILBERT) && (working_set_size > cpu_cache_params.last_level_cache_size)) {
    return BlockMapTraversalOrder::kFractalHilbert;
  } else if (RUY_OPT(FRACTAL_U)) { return BlockMapTraversalOrder::kFractalU; }
```

