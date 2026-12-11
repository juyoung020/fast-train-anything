# jnp.nonzero(size=1) 처럼 출력 크기를 고정해 동적 형상·호스트 동기화 회피 (`static-size-nonzero`)

- 분류: `thread-sync-reduction`
- 병목: `host-sync`, `recompilation`
- 사용 저장소: 1개

## 사례

### [sotetsuk/pgx](../../analyses/sotetsuk__pgx.md)

- 근거: [pgx/_src/games/go.py · _apply_action (ko_ix = jnp.nonzero(is_killed, size=1)[0][0])](https://github.com/sotetsuk/pgx/blob/87278d2d6e677fd87248c457207b59cfa42e578d/pgx/_src/games/go.py)
- 학습에 쓰는 법: PyTorch 의 nonzero 동기화 문제를 JAX/고정 크기 인덱스(size=, fill_value=) 로 회피하는 일반 요령
- 함정: 찾지 못하면 fill_value(0) 반환 — 이후 select 로 무효 처리

```
ko_ix = jnp.nonzero(is_killed, size=1)[0][0]
```

