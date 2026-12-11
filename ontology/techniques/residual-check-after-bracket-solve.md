# 근 찾기 xtol 이 아니라 물리 잔차(질량유량 상대오차)로 수렴을 다시 확인 (`residual-check-after-bracket-solve`)

- 분류: `convergence-control`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [nasa/turbo-design](../../analyses/nasa__turbo-design.md)

- 근거: [turbodesign/centrifugal/solver.py · _solve_coupled_meridional_velocity](https://github.com/nasa/turbo-design/blob/4be23d16d82d7d7264821f038937ba233cac7204/turbodesign/centrifugal/solver.py)
- 학습에 쓰는 법: 시뮬 내부 암시적 풀이(트림·접촉·평형)를 쓸 때 반복 횟수·xtol 대신 물리 잔차로 수렴을 확인하고 실패는 예외로 드러내 조용한 오답 데이터를 막는다.
- 함정: 브래킷 폭이 작아도 함수가 가파르면 잔차가 클 수 있다 — 반환값을 신뢰하기 전에 잔차를 재계산

```
# brentq's xtol bounds the bracket on Cm, not the physical mass-flux
# residual at the returned root, checking it is below residual_tol (relative to mdot)
Cm, info = brentq(residual, eps, V_star, xtol=1e-10, maxiter=max_iter, full_output=True)
if rel_resid > residual_tol: raise NotConverged(...)
```

