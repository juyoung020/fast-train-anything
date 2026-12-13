# sotetsuk/pgx — JAX board-game environments

## Overview
About 20 games including Go, chess and shogi, with every step JIT-able. For AlphaZero self-play.

## Techniques
1. **algebraic-invariant-instead-of-search**: [go.py](https://github.com/sotetsuk/pgx/blob/87278d2d6e677fd87248c457207b59cfa42e578d/pgx/_src/games/go.py) `_count`: per chain, a pseudo-liberty count n, the sum S of liberty indices, and the sum of squares Q. If `S² == Q·n`, all liberties are one point → atari, and that point = Q/S − 1. Atari detection without BFS.
2. **union-by-min-label**: when a stone is placed, adjacent chains are relabeled with the minimum id.
3. **static-size-nonzero** — `jnp.nonzero(is_killed, size=1)`.
4. **zobrist-xor-reduce** — gather + `lax.reduce(bitwise_xor)`.

## Anti-patterns
Area calculation is a while_loop flood fill → under vmap it runs as many iterations as the longest env.

## Sources
- https://github.com/sotetsuk/pgx/blob/87278d2d6e677fd87248c457207b59cfa42e578d/pgx/_src/games/go.py
