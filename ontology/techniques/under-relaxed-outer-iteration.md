# 외부 반복(목표 출력→질량유량)을 완화 계수로 섞어 갱신 (`under-relaxed-outer-iteration`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [nasa/turbo-design](../../analyses/nasa__turbo-design.md)

- 근거: [turbodesign/turbine_spool.py · TurbineSpool.solve_massflow_for_power](https://github.com/nasa/turbo-design/blob/4be23d16d82d7d7264821f038937ba233cac7204/turbodesign/turbine_spool.py)
- 학습에 쓰는 법: 고정점 반복이 들어간 환경 리셋·보정 루프에서 완화+클리핑으로 발산을 막는다.
- 함정: 기본 max_iter=8, relax=0.7, tol_rel=1e-3 — 수렴 안 하면 경고 없이 마지막 값을 쓸 수 있는지 호출 측에서 확인 필요(추정)

```
for _ in range(max_iter):
    ...
    if err_rel <= tol_rel: break
    mdot = float(np.clip(relax * mdot_update + (1.0 - relax) * achieved_mdot, lower, upper))
```

