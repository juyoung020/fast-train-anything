# Preallocate tree arrays with num_simulations+1 nodes, UNVISITED index mask, batched node writes via batch_update (`batched-preallocated-search-tree`)

- Category: `memory-layout`
- Bottleneck: `branch-divergence`, `python-overhead`
- Repositories: 1

Also known as: Preallocate tree arrays with nodes = num_simulations+1, UNVISITED index mask, per-batch node writes via batch_update

## Cases

### [google-deepmind/mctx](../../analyses/google-deepmind__mctx.md)

- Evidence: [mctx/_src/tree.py · Tree](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/tree.py), [mctx/_src/search.py · search (fori_loop), simulate (vmap+while_loop), expand batch_update](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/search.py)
- Use in training: Search-based RL (AlphaZero-style) batched on accelerators

