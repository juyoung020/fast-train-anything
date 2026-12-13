# Fix output size as in jnp.nonzero(size=1) to avoid dynamic shapes and host sync (`static-size-nonzero`)

- Category: `thread-sync-reduction`
- Bottleneck: `host-sync`, `recompilation`
- Repositories: 1

Also known as: Fix output size like jnp.nonzero(size=1) to avoid dynamic shapes and host synchronization

## Cases

### [sotetsuk/pgx](../../analyses/sotetsuk__pgx.md)

- Evidence: [pgx/_src/games/go.py · _apply_action (ko_ix = jnp.nonzero(is_killed, size=1)[0][0])](https://github.com/sotetsuk/pgx/blob/87278d2d6e677fd87248c457207b59cfa42e578d/pgx/_src/games/go.py)
- Use in training: A general trick to avoid PyTorch's nonzero synchronization issue with JAX/fixed-size indices (size=, fill_value=)
- Pitfalls: If not found it returns fill_value (0) - invalidated afterward with select

```
ko_ix = jnp.nonzero(is_killed, size=1)[0][0]
```

