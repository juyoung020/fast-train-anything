# 반복 국면 판정용 Zobrist 해시를 테이블 gather + lax.reduce(bitwise_xor) 로 계산, 이력 배열과 일괄 비교 (`zobrist-xor-reduce`)

- 분류: `vectorization`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개

## 사례

### [sotetsuk/pgx](../../analyses/sotetsuk__pgx.md)

- 근거: [pgx/_src/games/go.py · _compute_hash, _is_psk](https://github.com/sotetsuk/pgx/blob/87278d2d6e677fd87248c457207b59cfa42e578d/pgx/_src/games/go.py)
- 학습에 쓰는 법: 상태 중복 검사는 해시 + 고정 길이 이력 배열 비교로 분기 없이

```
to_reduce = ZOBRIST_BOARD[board, jnp.arange(board.shape[-1])]
return lax.reduce(to_reduce, 0, lax.bitwise_xor, (0,))
```

