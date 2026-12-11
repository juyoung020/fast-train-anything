# 이차 목적·선형 제약이면 라그랑주 헤시안=2W를 직접 넣어 AD 스윕 없이 뉴턴 1회 수렴 (`exact-hessian-injection-qp`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LSDOlab/lsdo_geo](../../analyses/LSDOlab__lsdo_geo.md)

- 근거: [lsdo_geo/core/parameterization/parameterization_solver.py · ParameterizationSolver.__init__](https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/core/parameterization/parameterization_solver.py), [lsdo_geo/optimization/optimization.py · NewtonOptimizer](https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/optimization/optimization.py)
- 학습에 쓰는 법: 내부 최적화(예 MPC QP)에서 알려진 2차 구조는 AD로 헤시안을 다시 구하지 말고 해석적으로 주입.

```
the Lagrangian Hessian with respect to alpha_s is mathematically exact 2W (since constraint
curvature nabla^2 c is zero). Setting this to True injects the constant 2W matrix directly
into the KKT matrix, completely bypassing reverse-mode autodiff sweeps ... converges in 1 Newton iteration
```

