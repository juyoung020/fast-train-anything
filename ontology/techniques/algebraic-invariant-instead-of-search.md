# 바둑 활로(단수) 판정을 BFS 대신 '의사 활로 수·인덱스 합·인덱스 제곱합' 불변량 등식으로 (`algebraic-invariant-instead-of-search`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `branch-divergence`, `iteration-count`
- 사용 저장소: 1개

## 사례

### [sotetsuk/pgx](../../analyses/sotetsuk__pgx.md)

- 근거: [pgx/_src/games/go.py · _count, _apply_action (is_atari = idx_sum**2 == idx_squared_sum * num_pseudo)](https://github.com/sotetsuk/pgx/blob/87278d2d6e677fd87248c457207b59cfa42e578d/pgx/_src/games/go.py)
- 학습에 쓰는 법: 그래프 탐색·가변 반복이 필요한 규칙 판정을 합·제곱합 같은 축소 연산 불변량으로 바꿔 vmap 친화적으로
- 함정: 등식은 모든 의사 활로가 같은 칸일 때만 성립(코시-슈바르츠 등호 조건) — 정수 오버플로 범위 확인 필요

```
idx_sum = jnp.where(is_empty, jnp.arange(1, size**2 + 1), 0)
idx_squared_sum = jnp.where(is_empty, jnp.arange(1, size**2 + 1) ** 2, 0)
is_atari = (idx_sum[chain_ix] ** 2) == idx_squared_sum[chain_ix] * num_pseudo[chain_ix]
single_liberty = (idx_squared_sum[chain_ix] // idx_sum[chain_ix]) - 1
```

