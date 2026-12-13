# On stone placement relabel adjacent friendly chain ids to the min id at once (incremental union), no per-step connected-component recompute (`union-by-min-label`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `branch-divergence`
- Repositories: 1

Also known as: When placing a stone, relabel the adjacent friendly chain ids to the minimum id in one go (incremental union) - no recomputation of connected components every step

## Cases

### [sotetsuk/pgx](../../analyses/sotetsuk__pgx.md)

- Evidence: [pgx/_src/games/go.py · _apply_action ("merge adjacent chains", smallest_id, jnp.where(mask, smallest_id, state.board))](https://github.com/sotetsuk/pgx/blob/87278d2d6e677fd87248c457207b59cfa42e578d/pgx/_src/games/go.py)
- Use in training: Store connectivity as labels in the state and update by broadcast comparison only around the changed point

```
smallest_id = jnp.min(jnp.where(should_merge, jnp.abs(tgt_ids), 9999))
mask = (state.board == new_id) | (should_merge[None, :] & (state.board[:, None] == tgt_ids[None, :])).any(axis=-1)
state = state._replace(board=jnp.where(mask, smallest_id, state.board))
```

