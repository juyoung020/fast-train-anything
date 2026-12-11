# 반복 솔버(Jacobi·다중격자 V-cycle·smoother)를 lax.scan 고정 횟수로, 수렴하면 cond로 건너뜀 (`fixed-iteration-scan-solver`)

- 분류: `divergence`
- 병목: `branch-divergence`, `host-sync`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [arriemeijer-creator/AeroJAX](../../analyses/arriemeijer-creator__AeroJAX.md)

- 근거: [pressure_solvers/multigrid_solver.py · poisson_multigrid](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/pressure_solvers/multigrid_solver.py), [pressure_solvers/multigrid_solver.py · poisson_jacobi](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/pressure_solvers/multigrid_solver.py)
- 학습에 쓰는 법: 환경 내부 반복 풀이를 고정 횟수 scan으로 두면 호스트 동기화 없이 jit·역전파 가능.
- 함정: 추정: vmap으로 배치하면 lax.cond가 select로 바뀌어 수렴해도 V-cycle을 계속 계산
- 함정: 기본 v_cycles=1(step_pure) — 정확도보다 실시간성 우선

```
def v_cycle_step(carry, i):
    p, converged = carry
    p_new = jax.lax.cond(converged, lambda: p, lambda: v_cycle(p, b, mask, 0))
    residual_norm_sq = jnp.sum(residual**2) * dx * dy   # avoid sqrt
    converged_new = residual_norm_sq < tolerance**2
p_final, _ = jax.lax.scan(v_cycle_step, (p, False), jnp.arange(v_cycles))[0]
```

