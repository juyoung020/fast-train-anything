# Compute Zobrist hashes for repetition detection via table gather + lax.reduce(bitwise_xor) and compare against history arrays in bulk (`zobrist-xor-reduce`)

- Category: `vectorization`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Compute the Zobrist hash for repetition detection with a table gather + lax.reduce(bitwise_xor) and compare in bulk against the history array

## Cases

### [sotetsuk/pgx](../../analyses/sotetsuk__pgx.md)

- Evidence: [pgx/_src/games/go.py · _compute_hash, _is_psk](https://github.com/sotetsuk/pgx/blob/87278d2d6e677fd87248c457207b59cfa42e578d/pgx/_src/games/go.py)
- Use in training: Do state-duplicate checks branch-free with a hash + fixed-length history array comparison

```
to_reduce = ZOBRIST_BOARD[board, jnp.arange(board.shape[-1])]
return lax.reduce(to_reduce, 0, lax.bitwise_xor, (0,))
```

