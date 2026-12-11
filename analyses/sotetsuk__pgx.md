# sotetsuk/pgx — JAX 보드게임 환경

## 개요
바둑·체스·장기 등 20여 게임, 모든 step이 JIT 가능. AlphaZero 셀프플레이용.

## 기법
1. **algebraic-invariant-instead-of-search** — [go.py](https://github.com/sotetsuk/pgx/blob/87278d2d6e677fd87248c457207b59cfa42e578d/pgx/_src/games/go.py) `_count`: 체인별 의사 활로 수 n, 활로 인덱스 합 S, 제곱합 Q. `S² == Q·n`이면 모든 활로가 한 칸 → 단수, 그 칸 = Q/S − 1. BFS 없이 단수 판정.
2. **union-by-min-label** — 돌 놓을 때 인접 체인을 최소 id로 재라벨.
3. **static-size-nonzero** — `jnp.nonzero(is_killed, size=1)`.
4. **zobrist-xor-reduce** — gather + `lax.reduce(bitwise_xor)`.

## 반면교사
영역 계산은 while_loop 플러드필 → vmap 하에서 최장 env 반복 수만큼.

## 출처
- https://github.com/sotetsuk/pgx/blob/87278d2d6e677fd87248c457207b59cfa42e578d/pgx/_src/games/go.py
