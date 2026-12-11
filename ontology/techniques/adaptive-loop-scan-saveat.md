# 저장점 축은 scan, 각 구간은 while_loop 거절 루프 + 보간으로 저장점에 정확히 맞춤 (`adaptive-loop-scan-saveat`)

- 분류: `jit-compilation`
- 병목: `python-overhead`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pnkraemer/probdiffeq](../../analyses/pnkraemer__probdiffeq.md)

- 근거: [probdiffeq/_ivpsolve/solvers_via_adaptive_steps.py · solve_adaptive_save_at (advance, cond_fun, body_fun, flow.scan)](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/_ivpsolve/solvers_via_adaptive_steps.py)
- 학습에 쓰는 법: 적응형 적분을 jit 안에 넣을 때 출력 격자는 고정 길이 scan 으로 두고 내부 스텝 수만 가변으로
- 함정: while_loop 를 인자로 받아 equinox while_loop(역방향 미분 가능판)로 교체 가능하게 함(examples/D0_equinox_while_loop.py)

```
advanced = while_loop(cond_fun, body_fun, init)
(_solution, state), solution = flow.scan(advance, ..., xs)
```

