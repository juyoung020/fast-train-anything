# 과제 규칙을 정수 인코딩 배열로 두고 lax.switch 디코딩을 scan — env 마다 다른 규칙도 같은 프로그램으로 vmap (`encoded-task-switch`)

- 분류: `divergence`
- 병목: `branch-divergence`, `recompilation`
- 사용 저장소: 1개

## 사례

### [dunnolab/xland-minigrid](../../analyses/dunnolab__xland-minigrid.md)

- 근거: [src/xminigrid/core/rules.py · check_rule (jax.lax.switch(encoding[0], ...), jax.lax.scan(_check, (grid, agent), encodings))](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/core/rules.py)
- 학습에 쓰는 법: 과제·시나리오가 env 마다 다른 메타 RL 에서 시나리오를 데이터(정수 배열)로 만들고 커널은 하나로
- 함정: vmap 아래 switch 는 12 개 규칙 전부를 계산 후 선택 — 저자가 주석으로 비용을 인정
- 함정: 빈 규칙(EmptyRule)을 패딩으로 써 규칙 수를 고정 형상으로 맞춤

```
# this is very costly, will evaluate all rules under vmap. Submit a PR if you know how to do it better!
grid, agent = jax.lax.switch(encoding[0], (lambda: EmptyRule.decode(encoding)(...), ...))
(grid, agent), _ = jax.lax.scan(_check, (grid, agent), encodings)
```

