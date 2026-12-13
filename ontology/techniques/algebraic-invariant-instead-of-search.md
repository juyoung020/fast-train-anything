# Go liberty (atari) check via pseudo-liberty count, index sum and index-square sum invariants instead of BFS (`algebraic-invariant-instead-of-search`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `branch-divergence`, `iteration-count`
- Repositories: 1

Also known as: Judge Go liberties (atari) by invariant equalities of 'pseudo-liberty count, index sum and index sum of squares' instead of BFS

## Cases

### [sotetsuk/pgx](../../analyses/sotetsuk__pgx.md)

- Evidence: [pgx/_src/games/go.py · _count, _apply_action (is_atari = idx_sum**2 == idx_squared_sum * num_pseudo)](https://github.com/sotetsuk/pgx/blob/87278d2d6e677fd87248c457207b59cfa42e578d/pgx/_src/games/go.py)
- Use in training: Replace rule judgments that need graph search or variable iteration with reduction-operation invariants such as sum and sum of squares to make them vmap-friendly
- Pitfalls: The equality holds only when all pseudo-liberties are the same point (equality condition of Cauchy-Schwarz) - the integer-overflow range must be checked

```
idx_sum = jnp.where(is_empty, jnp.arange(1, size**2 + 1), 0)
idx_squared_sum = jnp.where(is_empty, jnp.arange(1, size**2 + 1) ** 2, 0)
is_atari = (idx_sum[chain_ix] ** 2) == idx_squared_sum[chain_ix] * num_pseudo[chain_ix]
single_liberty = (idx_squared_sum[chain_ix] // idx_sum[chain_ix]) - 1
```

