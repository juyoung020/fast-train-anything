# 돌을 놓을 때 인접 아군 체인 id 들을 최소 id 로 한 번에 재라벨(증분 union) — 매 스텝 연결 성분 재계산 없음 (`union-by-min-label`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `branch-divergence`
- 사용 저장소: 1개

## 사례

### [sotetsuk/pgx](../../analyses/sotetsuk__pgx.md)

- 근거: [pgx/_src/games/go.py · _apply_action ("merge adjacent chains", smallest_id, jnp.where(mask, smallest_id, state.board))](https://github.com/sotetsuk/pgx/blob/87278d2d6e677fd87248c457207b59cfa42e578d/pgx/_src/games/go.py)
- 학습에 쓰는 법: 연결 구조를 상태에 라벨로 저장해 두고 변경 지점 주변만 브로드캐스트 비교로 갱신

```
smallest_id = jnp.min(jnp.where(should_merge, jnp.abs(tgt_ids), 9999))
mask = (state.board == new_id) | (should_merge[None, :] & (state.board[:, None] == tgt_ids[None, :])).any(axis=-1)
state = state._replace(board=jnp.where(mask, smallest_id, state.board))
```

